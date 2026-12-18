"""Hierarchical agentic labeling: runner -> bib -> shoes -> brand -> category -> model.

The output is drafts for a person to check, never ground truth (docs/RECOGNITION.md).

    # free: find runners and shoes, build the requests, estimate the cost
    python -m shoedet.agent_label data/muse/races data/muse/agent --limit 20 --dry-run
    # paid (Claude API): needs --allow-paid; --max-runners caps the spend
    python -m shoedet.agent_label data/muse/races data/muse/agent --limit 20 --allow-paid --max-runners 100

Steps
1. Find runners and shoes with Grounding DINO (local, free), and give each shoe
   to the runner whose box holds it (shoe centre in the runner's lower part).
2. One Claude call per runner. It sees the runner crop with numbered shoe boxes
   and a zoomed crop of each shoe, reads the bib, then for each shoe settles the
   brand (from logos), then the category, then a model from that brand's catalog
   entries, answering "unsure" at the first level it can't settle. The catalog
   text (shoedet.catalog.describe) is the knowledge it reasons over; it goes in a
   cached system prompt, so it's paid for in full once per run.
3. Vote: answers with the same legible bib (several frames, or several photos of
   one runner) are pooled; a brand or model needs 60% of the confidence weight.
4. Check: a model must be in the catalog. Anything else, low confidence, a split
   vote, an unread bib or a refusal is flagged for review. Models outside the
   catalog are marked for a web check (not automated yet).

Files in out_dir: detections.json (step 1, reused between runs), agent_raw.jsonl
(every reply with its token counts; a rerun skips runners already there),
agent_runners.json (one row per runner after voting), drafts.json (boxes for
tools/pilot_labeler.html), summary.json (counts and cost). The drafts carry no
agent answers unless --show-answers, so whoever checks them isn't anchored.
Everything here holds per-runner data: keep out_dir under data/, never publish it.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from .boxes import Box
from .catalog import canonical_model, describe, features, load_catalog
from .classify import UNCLEAR, load_brands

ROOT = Path(__file__).resolve().parents[2]
BRANDS_FILE = ROOT / "configs" / "brands.txt"
CATEGORIES = ["super", "plated", "trainer", "unsure"]
DETECT_PROMPT = "person. running shoe."
# US$ per million tokens: Anthropic list prices (checked 2026-11); cache write assumed 1.25x input.
PRICES = {"claude-opus-5-5": {"in": 4.0, "out": 20.0, "cache_read": 0.20, "cache_write": 5.0}}
EST_OUTPUT_TOKENS = 1500  # assumption for the dry-run estimate at effort "medium"; measure on a pilot
MIN_SIDE = 12  # shoes with a shorter side are ignored in scoring (testset.py), so not worth asking about


# --- step 1: runners and their shoes ------------------------------------------------

def assign_shoes(persons: list[Box], shoes: list[Box]) -> tuple[dict[int, list[Box]], list[Box]]:
    """Give each shoe to the smallest runner box whose lower part holds the shoe's centre."""
    owned: dict[int, list[Box]] = defaultdict(list)
    loose = []
    for s in shoes:
        cx, cy = (s.x1 + s.x2) / 2, (s.y1 + s.y2) / 2
        fits = [i for i, p in enumerate(persons)
                if p.x1 <= cx <= p.x2 and p.y1 + 0.55 * (p.y2 - p.y1) <= cy <= p.y2 + 0.1 * (p.y2 - p.y1)]
        if fits:
            owned[min(fits, key=lambda i: persons[i].width * persons[i].height)].append(s)
        else:
            loose.append(s)
    return owned, loose


def detect(rgb: np.ndarray, finder, min_person: float = 0.3, min_shoe: float = 0.3) -> dict:
    boxes = finder.find(rgb)
    persons = [b for b in boxes if b.label == "person" and b.score >= min_person]
    shoes = [b for b in boxes if b.label == "shoe" and b.score >= min_shoe]
    owned, loose = assign_shoes(persons, shoes)
    r = lambda b: [round(b.x1, 1), round(b.y1, 1), round(b.x2, 1), round(b.y2, 1), round(b.score, 3)]
    runners = [{"box": r(persons[i]), "shoes": [r(s) for s in sorted(ss, key=lambda b: b.x1)]}
               for i, ss in sorted(owned.items(), key=lambda kv: persons[kv[0]].x1)]
    return {"w": rgb.shape[1], "h": rgb.shape[0], "runners": runners, "loose_shoes": [r(s) for s in loose]}


def askable(runner: dict) -> bool:
    return any(min(s[2] - s[0], s[3] - s[1]) >= MIN_SIDE for s in runner["shoes"])


# --- step 2: one structured question per runner ---------------------------------------

def _crop(rgb: np.ndarray, box, pad: float) -> tuple[np.ndarray, int, int]:
    h, w = rgb.shape[:2]
    x1, y1, x2, y2 = box[:4]
    px, py = (x2 - x1) * pad, (y2 - y1) * pad
    a, b = max(0, int(x1 - px)), max(0, int(y1 - py))
    c, d = min(w, int(x2 + px) + 1), min(h, int(y2 + py) + 1)
    return rgb[b:d, a:c].copy(), a, b


def _fit(img: np.ndarray, side: int) -> np.ndarray:
    s = side / max(img.shape[:2])
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC
    return cv2.resize(img, (max(1, round(img.shape[1] * s)), max(1, round(img.shape[0] * s))), interpolation=interp)


def runner_views(rgb: np.ndarray, runner: dict, runner_side: int = 1024, shoe_side: int = 384) -> list[np.ndarray]:
    """The runner crop with numbered shoe boxes, then one zoomed crop per shoe."""
    crop, ox, oy = _crop(rgb, runner["box"], 0.08)
    marked = crop.copy()
    for i, s in enumerate(runner["shoes"], 1):
        p1, p2 = (int(s[0] - ox), int(s[1] - oy)), (int(s[2] - ox), int(s[3] - oy))
        cv2.rectangle(marked, p1, p2, (255, 200, 0), 2)
        cv2.putText(marked, str(i), (p1[0], max(14, p1[1] - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 200, 0), 2)
    return [_fit(marked, runner_side)] + [_fit(_crop(rgb, s, 0.25)[0], shoe_side) for s in runner["shoes"]]


def image_tokens(img: np.ndarray) -> int:
    """Rough image token count (width x height / 750), for estimates only."""
    return int(img.shape[0] * img.shape[1] / 750) + 1


def catalog_text(catalog: dict | None = None) -> str:
    catalog = catalog if catalog is not None else load_catalog()
    lines = []
    for brand, models in catalog.items():
        lines.append(f"## {brand}")
        lines += [f"- {describe(brand, m['name'])}" for m in models]
    return "\n".join(lines)


def system_prompt(brands: list[str], catalog: dict | None = None) -> str:
    named = ", ".join(b for b in brands if b not in (UNCLEAR, "Other"))
    return f"""You label running shoes in race photos for a research dataset. Work top-down and stop at the first level you can't settle; an honest "unsure" is worth more than a guess.

1. Runner: is the main person in the crop a runner in the race (not a spectator, marshal or photographer)? Boxes can be off: list any numbered shoe that is on a different person than the main one.
   Bib: the main runner's race bib number, only if every digit is legible; otherwise "". Never guess digits.
2. For each numbered shoe, in this order:
   a. brand: from logos and brand marks only (a swoosh, three stripes, the Asics stripes, HOKA lettering, the On logo, ...). Colour or silhouette alone is not enough. One of: {", ".join(brands)}. "Other" for a brand outside {named}; "{UNCLEAR}" when no mark is visible.
   b. category: super (carbon-plated marathon racer), plated, trainer, or unsure. Only after the brand.
   c. model: only a model listed below under that brand, by its exact name, and only if it clearly matches better than that brand's other models; otherwise "unsure". Older shoes not in the list are "unsure" too.
   d. evidence: the visible features behind your answers, in a few words.
Confidences are your probability, from 0 to 1, that the answer at that level is right. The two shoes of one runner are usually the same model, but answer each from what you can see.

Shoe catalog (looks summarised from published reviews; blank details were not verified):
{catalog_text(catalog)}"""


def answer_schema(brands: list[str]) -> dict:
    shoe = {
        "type": "object",
        "properties": {
            "shoe": {"type": "integer"},
            "brand": {"type": "string", "enum": brands},
            "brand_confidence": {"type": "number"},
            "category": {"type": "string", "enum": CATEGORIES},
            "model": {"type": "string"},
            "model_confidence": {"type": "number"},
            "evidence": {"type": "string"},
        },
        "required": ["shoe", "brand", "brand_confidence", "category", "model", "model_confidence", "evidence"],
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {"is_runner": {"type": "boolean"},
                       "other_person_shoes": {"type": "array", "items": {"type": "integer"}},
                       "bib": {"type": "string"}, "bib_confidence": {"type": "number"},
                       "shoes": {"type": "array", "items": shoe}},
        "required": ["is_runner", "other_person_shoes", "bib", "bib_confidence", "shoes"],
        "additionalProperties": False,
    }


def _conf(v) -> float:
    try:
        return min(1.0, max(0.0, float(v)))
    except (TypeError, ValueError):
        return 0.0


def parse_reply(text: str, n_shoes: int, brands: list[str]) -> dict:
    """The model's JSON reply, cleaned: unknown brands become Unclear, models are matched to the catalog."""
    try:
        data = json.loads(text[text.index("{"): text.rindex("}") + 1])
    except (ValueError, json.JSONDecodeError):
        return {"bib": "", "bib_confidence": 0.0, "shoes": [], "error": "unreadable reply"}
    lookup = {b.lower(): b for b in brands}
    shoes = {}
    for s in data.get("shoes") or []:
        try:
            n = int(s.get("shoe"))
        except (TypeError, ValueError):
            continue
        if not 1 <= n <= n_shoes or n in shoes:
            continue
        brand = lookup.get(str(s.get("brand", "")).strip().lower(), UNCLEAR)
        raw = str(s.get("model") or "").strip()
        model, in_catalog = None, False
        if raw and raw.lower() != "unsure" and brand not in (UNCLEAR,):
            model = canonical_model(brand, raw) if brand != "Other" else raw
            in_catalog = features(brand, model) is not None
        cat = str(s.get("category", "unsure")).lower()
        shoes[n] = {"shoe": n, "brand": brand, "brand_confidence": _conf(s.get("brand_confidence")),
                    "category": cat if cat in CATEGORIES else "unsure", "model": model,
                    "model_in_catalog": in_catalog, "model_confidence": _conf(s.get("model_confidence")) if model else 0.0,
                    "evidence": str(s.get("evidence", ""))[:300]}
    bib = "".join(ch for ch in str(data.get("bib") or "") if ch.isalnum())
    other = set()
    for v in data.get("other_person_shoes") or []:
        try:
            other.add(int(v))
        except (TypeError, ValueError):
            pass
    for n in shoes:
        shoes[n]["other_person"] = n in other
    return {"is_runner": data.get("is_runner") is not False, "bib": bib,
            "bib_confidence": _conf(data.get("bib_confidence")) if bib else 0.0,
            "shoes": [shoes[k] for k in sorted(shoes)]}


class ClaudeLabeler:
    """Asks Claude about one runner at a time. The client is injectable for tests."""

    def __init__(self, model: str = "claude-opus-5-5", effort: str = "medium", brands: list[str] | None = None,
                 client=None, fallbacks: bool = True, catalog: dict | None = None):
        if client is None:
            import anthropic

            client = anthropic.Anthropic()
        self.client, self.model, self.effort, self.fallbacks = client, model, effort, fallbacks
        self.brands = brands or load_brands(BRANDS_FILE)
        self.system = system_prompt(self.brands, catalog)
        self.schema = answer_schema(self.brands)

    def ask(self, views: list[np.ndarray]) -> tuple[dict, dict]:
        content = [{"type": "text", "text": f"Runner crop. Numbered boxes mark shoes 1 to {len(views) - 1}."}]
        content.append(_image_block(views[0]))
        for i, v in enumerate(views[1:], 1):
            content += [{"type": "text", "text": f"Shoe {i}, zoomed:"}, _image_block(v)]
        request = dict(
            model=self.model,
            max_tokens=16000,  # thinking counts toward this; Opus 5.5 always thinks, effort sets how much
            system=[{"type": "text", "text": self.system, "cache_control": {"type": "ephemeral"}}],
            output_config={"effort": self.effort, "format": {"type": "json_schema", "schema": self.schema}},
            messages=[{"role": "user", "content": content}],
        )
        if self.fallbacks:
            response = self.client.beta.messages.create(betas=["server-side-fallback-2026-07-01"], fallbacks="default",
                                                        **request)
        else:
            response = self.client.messages.create(**request)
        u = response.usage
        usage = {"input": u.input_tokens, "output": u.output_tokens,
                 "cache_read": getattr(u, "cache_read_input_tokens", 0) or 0,
                 "cache_write": getattr(u, "cache_creation_input_tokens", 0) or 0,
                 "model": getattr(response, "model", self.model), "stop_reason": response.stop_reason}
        if response.stop_reason == "refusal":
            return {"bib": "", "bib_confidence": 0.0, "shoes": [], "error": "refused"}, usage
        text = next((b.text for b in response.content if b.type == "text"), "")
        return parse_reply(text, len(views) - 1, self.brands), usage


def _image_block(rgb: np.ndarray) -> dict:
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise ValueError("couldn't encode image")
    return {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                        "data": base64.standard_b64encode(buf.tobytes()).decode("ascii")}}


def cost(usage: dict, model: str = "claude-opus-5-5") -> float:
    p = PRICES.get(model)
    if p is None:
        return float("nan")
    return (usage["input"] * p["in"] + usage["output"] * p["out"] + usage["cache_read"] * p["cache_read"]
            + usage["cache_write"] * p["cache_write"]) / 1e6


# --- steps 3 and 4: vote and check ----------------------------------------------------

def _weighted(pairs: list[tuple[str, float]]) -> tuple[str | None, float, float]:
    """Winner, its share of the weight, and its mean confidence."""
    w: Counter = Counter()
    confs: dict[str, list[float]] = defaultdict(list)
    for k, c in pairs:
        w[k] += max(c, 1e-6)
        confs[k].append(c)
    if not w:
        return None, 0.0, 0.0
    k, v = w.most_common(1)[0]
    return k, v / sum(w.values()), sum(confs[k]) / len(confs[k])


def vote(observations: list[dict], min_share: float = 0.6, min_conf: float = 0.7, bib_conf: float = 0.8) -> list[dict]:
    """One row per runner. Observations with the same legible bib are the same runner."""
    groups: dict[str, list[dict]] = defaultdict(list)
    for o in observations:
        a = o["answer"]
        key = f"bib:{a['bib']}" if a.get("bib") and a.get("bib_confidence", 0) >= bib_conf else f"{o['image']}#{o['runner']}"
        groups[key].append(o)
    rows = []
    for key, obs in groups.items():
        shoes = [s for o in obs for s in o["answer"].get("shoes", []) if not s.get("other_person")]
        review = []
        is_runner = all(o["answer"].get("is_runner", True) for o in obs)
        if not is_runner:
            review.append("not a runner (spectator?): leave out of race stats")
        if any(o["answer"].get("error") for o in obs):
            review.append("no usable answer: " + ", ".join(sorted({o["answer"]["error"] for o in obs if o["answer"].get("error")})))
        brand, b_share, b_conf = _weighted([(s["brand"], s["brand_confidence"]) for s in shoes if s["brand"] != UNCLEAR])
        if brand is None:
            brand = UNCLEAR
            review.append("brand unclear")
        elif b_share < min_share:
            review.append(f"brands disagree ({b_share:.0%} for {brand})")
            brand = UNCLEAR
        elif b_conf < min_conf:
            review.append(f"low brand confidence ({b_conf:.2f})")
        same = [s for s in shoes if s["brand"] == brand]
        category, c_share, _ = _weighted([(s["category"], s["brand_confidence"]) for s in same if s["category"] != "unsure"])
        if category is None or c_share < min_share:
            category = "unsure"
        model, m_share, m_conf = _weighted([(s["model"], s["model_confidence"]) for s in same if s["model"]])
        outside = sorted({s["model"] for s in same if s["model"] and not s["model_in_catalog"]})
        if outside:
            review.append("model not in catalog, check online: " + ", ".join(outside))
        if model is not None and (m_share < min_share or model in outside):
            if m_share < min_share:
                review.append(f"models disagree ({m_share:.0%} for {model})")
            model = None
        elif model is not None and m_conf < min_conf:
            review.append(f"low model confidence ({m_conf:.2f})")
        bib = key[4:] if key.startswith("bib:") else ""
        if not bib:
            review.append("bib not read")
        rows.append({"runner": key, "bib": bib, "images": sorted({o["image"] for o in obs}), "observations": len(obs), "is_runner": is_runner,
                     "shoes_seen": len(shoes), "brand": brand, "brand_share": round(b_share, 3), "category": category,
                     "model": model, "model_share": round(m_share, 3) if model else 0.0, "review": review})
    return rows


def labeler_drafts(detections: dict, raw: dict, name: str, images_dir: str, show_answers: bool = False) -> dict:
    """Every detected shoe as a draft box for tools/pilot_labeler.html."""
    images = []
    for file, d in sorted(detections.items()):
        shoes = []
        for i, r in enumerate(d["runners"]):
            ans = {s["shoe"]: s for s in raw.get(f"{file}#{i}", {}).get("answer", {}).get("shoes", [])}
            for n, b in enumerate(r["shoes"], 1):
                o = {"box": b[:4], "brand": None, "model": None, "draft": True, "score": b[4]}
                if show_answers and n in ans:
                    o["brand"], o["model"] = ans[n]["brand"], ans[n]["model"]
                shoes.append(o)
        shoes += [{"box": b[:4], "brand": None, "model": None, "draft": True, "score": b[4]} for b in d["loose_shoes"]]
        images.append({"file": file, "shoes": shoes})
    return {"name": name, "race": "", "camera": "", "images_dir": images_dir,
            "drafted_with": "shoedet.agent_label", "images": images}


# --- run -------------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("images_dir")
    p.add_argument("out_dir")
    p.add_argument("--limit", type=int, default=None, help="only the first N images")
    p.add_argument("--dry-run", action="store_true", help="detect and estimate the cost; no API calls")
    p.add_argument("--allow-paid", action="store_true", help="required to call the Claude API")
    p.add_argument("--max-runners", type=int, default=50, help="stop after this many paid calls (default 50)")
    p.add_argument("--model", default="claude-opus-5-5")
    p.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
    p.add_argument("--show-answers", action="store_true", help="pre-fill the agent's brand and model in drafts.json")
    a = p.parse_args(argv)
    if not a.dry_run and not a.allow_paid:
        p.error("this calls a paid API: pass --allow-paid (with --max-runners), or use --dry-run")

    src, out = Path(a.images_dir), Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = sorted(q for q in src.iterdir() if q.suffix.lower() in (".jpg", ".jpeg", ".png"))[: a.limit]
    det_file = out / "detections.json"
    detections = json.loads(det_file.read_text()) if det_file.exists() else {}
    todo = [q for q in paths if q.name not in detections]
    if todo:
        from .adapters.local import GroundingDinoFinder

        finder = GroundingDinoFinder(prompt=DETECT_PROMPT)
        for i, q in enumerate(todo, 1):
            rgb = cv2.cvtColor(cv2.imread(str(q)), cv2.COLOR_BGR2RGB)
            detections[q.name] = detect(rgb, finder)
            det_file.write_text(json.dumps(detections))
            print(f"detect {i}/{len(todo)} {q.name}: {len(detections[q.name]['runners'])} runners", flush=True)
    names = [q.name for q in paths]
    jobs = [(f, i, r) for f in names for i, r in enumerate(detections[f]["runners"]) if askable(r)]

    brands = load_brands(BRANDS_FILE)
    system_tokens = len(system_prompt(brands)) // 4 + 1
    summary = {"images": len(names), "runners_found": sum(len(detections[f]["runners"]) for f in names),
               "runners_to_ask": len(jobs), "loose_shoes": sum(len(detections[f]["loose_shoes"]) for f in names),
               "model": a.model, "effort": a.effort}
    if a.dry_run:
        img_tokens = 0
        for f, i, r in jobs:
            rgb = cv2.cvtColor(cv2.imread(str(src / f)), cv2.COLOR_BGR2RGB)
            img_tokens += sum(image_tokens(v) for v in runner_views(rgb, r))
        n = len(jobs)
        est = {"input": img_tokens + 60 * n, "output": EST_OUTPUT_TOKENS * n,
               "cache_write": system_tokens if n else 0, "cache_read": system_tokens * max(0, n - 1)}
        summary |= {"estimate": est, "estimated_usd": round(cost(est, a.model), 2),
                    "estimate_note": f"image tokens ~ w*h/750, catalog prompt ~ chars/4, {EST_OUTPUT_TOKENS} output tokens per runner (assumed)"}
        (out / "summary.json").write_text(json.dumps(summary, indent=1))
        print(json.dumps(summary, indent=1))
        return

    raw_file = out / "agent_raw.jsonl"
    raw = {}
    if raw_file.exists():
        for line in raw_file.read_text().splitlines():
            o = json.loads(line)
            raw[f"{o['image']}#{o['runner']}"] = o
    labeler = ClaudeLabeler(model=a.model, effort=a.effort, brands=brands)
    spent = 0
    with raw_file.open("a") as fh:
        for f, i, r in jobs:
            if f"{f}#{i}" in raw:
                continue
            if spent >= a.max_runners:
                print(f"stopped at --max-runners {a.max_runners}")
                break
            rgb = cv2.cvtColor(cv2.imread(str(src / f)), cv2.COLOR_BGR2RGB)
            answer, usage = labeler.ask(runner_views(rgb, r))
            o = {"image": f, "runner": i, "box": r["box"], "answer": answer, "usage": usage,
                 "usd": round(cost(usage, a.model), 5)}
            raw[f"{f}#{i}"] = o
            fh.write(json.dumps(o) + "\n")
            fh.flush()
            spent += 1
            print(f"{f} runner {i}: bib {answer['bib'] or '-'}, "
                  f"{[(s['brand'], s['model']) for s in answer['shoes']]}, ${o['usd']:.3f}", flush=True)
    obs = [o for o in raw.values() if o["image"] in set(names)]
    rows = vote(obs)
    (out / "agent_runners.json").write_text(json.dumps(rows, indent=1))
    (out / "drafts.json").write_text(json.dumps(
        labeler_drafts({f: detections[f] for f in names}, raw, out.name,
                       os.path.relpath(src.resolve(), out.resolve()), a.show_answers), indent=1))
    summary |= {"asked": len(obs), "usd": round(sum(o["usd"] for o in obs), 2),
                "brands": dict(Counter(r["brand"] for r in rows).most_common()),
                "models_named": sum(bool(r["model"]) for r in rows),
                "needs_review": sum(bool(r["review"]) for r in rows), "bibs_read": sum(bool(r["bib"]) for r in rows)}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
