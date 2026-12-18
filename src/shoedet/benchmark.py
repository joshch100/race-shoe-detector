"""Score shoe detectors and brand namers on a held-out, hand-labeled test set.

    python -m shoedet.benchmark data/testsets/cim-v1/testset.json \\
        --detectors rfdetr,grounding-dino,owlv2 --classifiers shoe-classifier,claude \\
        --opt rfdetr.weights=runs/detector/checkpoint_best_total.pth \\
        --allow-paid --max-crops 50 --out runs/bench/pilot

Detection: AP@0.5, AP@0.5:0.95 (COCO-style, 101-point), recall@0.5, ms per frame.
Naming (on the labeled boxes, so every namer sees the same crops): brand top-1,
brand macro F1, coverage, accuracy when answered, model top-1, ms and tokens per
crop, US$ per 1,000 crops. Headline numbers carry 95% bootstrap intervals.

Writes results.json and report.md. The plan behind it is docs/BENCHMARK.md.
"""

from __future__ import annotations

import argparse
import json
import platform
import random
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from .boxes import Box
from .classify import UNCLEAR
from .catalog import canonical_model
from .models import FINDERS, NAMERS, Naming, load_finder, load_namer, name_shoes

IOU_THRESHOLDS = [0.5 + 0.05 * i for i in range(10)]


# --- test set ------------------------------------------------------------------


@dataclass
class LabeledShoe:
    box: tuple[float, float, float, float]
    brand: str | None = None
    model: str | None = None
    ignore: bool = False


@dataclass
class TestImage:
    path: Path
    shoes: list[LabeledShoe]
    time_s: float | None = None


@dataclass
class TestSet:
    name: str
    race: str | None
    camera: str | None
    images: list[TestImage]

    @property
    def n_shoes(self) -> int:
        return sum(1 for im in self.images for s in im.shoes if not s.ignore)


def load_testset(path: str | Path) -> TestSet:
    path = Path(path)
    data = json.loads(path.read_text())
    root = path.parent / data.get("images_dir", ".")
    unreviewed = sum(1 for im in data["images"] for s in im.get("shoes", []) if s.get("draft"))
    if unreviewed:
        raise ValueError(f"{path}: {unreviewed} draft boxes were never reviewed; finish them in the labeler first")
    images = []
    for im in data["images"]:
        shoes = [LabeledShoe(tuple(map(float, s["box"])), s.get("brand"), s.get("model") or None, bool(s.get("ignore", False)))
                 for s in im.get("shoes", [])]
        images.append(TestImage(root / im["file"], shoes, im.get("time_s")))
    return TestSet(data.get("name", path.stem), data.get("race"), data.get("camera"), images)


def leakage_warnings(test: TestSet, train: TestSet) -> list[str]:
    """Same race and camera, or the same image file, in both sets."""
    warnings = []
    if test.race and test.race == train.race and test.camera == train.camera:
        warnings.append(f"test and training sets share race and camera ({test.race}, {test.camera}); "
                        "scores will flatter the model")
    shared = {im.path.name for im in test.images} & {im.path.name for im in train.images}
    if shared:
        warnings.append(f"{len(shared)} image file(s) appear in both sets, e.g. {sorted(shared)[0]}")
    return warnings


def read_rgb(path: Path) -> np.ndarray:
    bgr = cv2.imread(str(path))
    if bgr is None:
        raise FileNotFoundError(f"can't read test image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def crop(rgb: np.ndarray, box: tuple[float, float, float, float], pad: float = 0.15) -> np.ndarray:
    h, w = rgb.shape[:2]
    b = Box(*box).padded(pad, w, h)
    y1, x1 = int(b.y1), int(b.x1)
    return rgb[y1 : max(int(b.y2), y1 + 1), x1 : max(int(b.x2), x1 + 1)]


# --- detection metrics ----------------------------------------------------------


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def average_precision(preds: list[list[Box]], truths: list[list[LabeledShoe]], thr: float = 0.5) -> tuple[float, float]:
    """COCO-style AP (101-point interpolated) and max recall for one class at one IoU threshold.

    preds[i] and truths[i] belong to image i. Predictions that best match an
    `ignore` shoe count as neither right nor wrong.
    """
    scored = []  # (score, is_tp)
    n_gt = 0
    for boxes, gts in zip(preds, truths):
        keep = [g for g in gts if not g.ignore]
        ign = [g for g in gts if g.ignore]
        n_gt += len(keep)
        used = [False] * len(keep)
        for b in sorted(boxes, key=lambda b: -b.score):
            xy = (b.x1, b.y1, b.x2, b.y2)
            best, bi = thr, -1
            for i, g in enumerate(keep):
                v = iou(xy, g.box)
                if not used[i] and v >= best:
                    best, bi = v, i
            if bi >= 0:
                used[bi] = True
                scored.append((b.score, True))
            elif any(iou(xy, g.box) >= thr for g in ign):
                continue
            else:
                scored.append((b.score, False))
    if n_gt == 0:
        return float("nan"), float("nan")
    scored.sort(key=lambda s: -s[0])
    tp = np.cumsum([1 if t else 0 for _, t in scored]) if scored else np.array([0])
    fp = np.cumsum([0 if t else 1 for _, t in scored]) if scored else np.array([0])
    recall = tp / n_gt
    precision = tp / np.maximum(tp + fp, 1)
    for i in range(len(precision) - 2, -1, -1):  # precision envelope
        precision[i] = max(precision[i], precision[i + 1])
    ap = 0.0
    for r in np.linspace(0, 1, 101):
        idx = np.searchsorted(recall, r, side="left")
        ap += precision[idx] if idx < len(precision) else 0.0
    return ap / 101, float(recall[-1]) if scored else 0.0


def bootstrap(stat, n_items: int, n: int = 1000, seed: int = 0) -> tuple[float, float]:
    """95% interval of stat(indices) over resampled item indices."""
    if n <= 0 or n_items == 0:
        return float("nan"), float("nan")
    rng = random.Random(seed)
    vals = []
    for _ in range(n):
        v = stat([rng.randrange(n_items) for _ in range(n_items)])
        if v == v:  # skip NaN
            vals.append(v)
    if not vals:
        return float("nan"), float("nan")
    vals.sort()
    return vals[int(0.025 * (len(vals) - 1))], vals[int(0.975 * (len(vals) - 1))]


# --- naming metrics -------------------------------------------------------------


def macro_f1(truth: list[str], pred: list[str]) -> float:
    """Mean F1 over the brands present in truth; 'Unclear' predictions count as misses."""
    classes = sorted(set(truth))
    if not classes:
        return float("nan")
    f1s = []
    for c in classes:
        tp = sum(t == c and p == c for t, p in zip(truth, pred))
        fp = sum(t != c and p == c for t, p in zip(truth, pred))
        fn = sum(t == c and p != c for t, p in zip(truth, pred))
        f1s.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f1s))


def _norm(s: str | None) -> str:
    return " ".join((s or "").lower().replace("-", " ").split())


def naming_scores(truth: list[str], pred: list[str], truth_models: list[str | None], pred_models: list[str | None]) -> dict:
    n = len(truth)
    answered = [i for i in range(n) if pred[i] != UNCLEAR]
    with_model = [i for i in range(n) if truth_models[i]]
    return {
        "n_crops": n,
        "brand_top1": sum(truth[i] == pred[i] for i in range(n)) / n if n else float("nan"),
        "brand_macro_f1": macro_f1(truth, pred),
        "coverage": len(answered) / n if n else float("nan"),
        "accuracy_when_answered": (sum(truth[i] == pred[i] for i in answered) / len(answered)) if answered else float("nan"),
        "n_with_model": len(with_model),
        "model_top1": (sum(_norm(truth_models[i]) == _norm(pred_models[i]) for i in with_model) / len(with_model))
        if with_model else float("nan"),
    }


# --- running candidates ---------------------------------------------------------


@dataclass
class DetectionResult:
    name: str
    ap50: float
    ap50_95: float
    recall50: float
    ap50_ci: tuple[float, float]
    ms_per_frame: float
    n_images: int
    n_shoes: int
    info: dict = field(default_factory=dict)


def run_detector(name: str, finder, test: TestSet, n_boot: int = 1000, min_score: float = 0.0) -> DetectionResult:
    preds, truths, times = [], [], []
    for im in test.images:
        rgb = read_rgb(im.path)
        t0 = time.perf_counter()
        boxes = finder.find(rgb)
        times.append(time.perf_counter() - t0)
        preds.append([b for b in boxes if b.score >= min_score])
        truths.append(im.shoes)
    ap50, rec = average_precision(preds, truths, 0.5)
    ap = float(np.mean([average_precision(preds, truths, t)[0] for t in IOU_THRESHOLDS]))
    ci = bootstrap(lambda idx: average_precision([preds[i] for i in idx], [truths[i] for i in idx], 0.5)[0],
                   len(preds), n_boot)
    warm = times[1:] or times  # skip the first call: model loading and warm-up
    return DetectionResult(name, ap50, ap, rec, ci, 1000 * float(np.mean(warm)), len(preds), test.n_shoes,
                           getattr(finder, "info", {}))


@dataclass
class NamingResult:
    name: str
    scores: dict
    top1_ci: tuple[float, float]
    f1_ci: tuple[float, float]
    ms_per_crop: float
    tokens_in_per_crop: float
    tokens_out_per_crop: float
    usd_per_1k_crops: float | None
    n_unclear_truth: int
    info: dict = field(default_factory=dict)


def labeled_crops(test: TestSet, max_crops: int | None = None, seed: int = 0):
    """(crop, brand, model) for every labeled, non-ignored shoe with a brand; plus the count of 'Unclear' labels."""
    items, unclear = [], 0
    for im in test.images:
        rgb = None
        for s in im.shoes:
            if s.ignore or not s.brand:
                continue
            if s.brand == UNCLEAR:
                unclear += 1
                continue
            rgb = read_rgb(im.path) if rgb is None else rgb
            items.append((crop(rgb, s.box), s.brand, s.model))
    if max_crops is not None and len(items) > max_crops:
        items = random.Random(seed).sample(items, max_crops)
    return items, unclear


def run_namer(name: str, namer, crops_labels, n_unclear: int, n_boot: int = 1000, batch: int = 16) -> NamingResult:
    crops = [c for c, _, _ in crops_labels]
    namings: list[Naming] = []
    elapsed = 0.0
    for i in range(0, len(crops), batch):
        t0 = time.perf_counter()
        namings += name_shoes(namer, crops[i : i + batch])
        elapsed += time.perf_counter() - t0
    truth = [b for _, b, _ in crops_labels]
    pred = [n.brand for n in namings]
    # Compare models by catalog name, so "VF3" and "Vaporfly 3" count as the same shoe.
    truth_models = [canonical_model(b, m) for _, b, m in crops_labels]
    pred_models = [canonical_model(b, n.model) for b, n in zip(pred, namings)]
    scores = naming_scores(truth, pred, truth_models, pred_models)
    top1_ci = bootstrap(lambda idx: float(np.mean([truth[i] == pred[i] for i in idx])), len(truth), n_boot)
    f1_ci = bootstrap(lambda idx: macro_f1([truth[i] for i in idx], [pred[i] for i in idx]), len(truth), n_boot)
    n = max(len(namings), 1)
    tin = sum(x.input_tokens for x in namings) / n
    tout = sum(x.output_tokens for x in namings) / n
    price = getattr(namer, "price_per_mtok", None)  # (input, output) US$ per million tokens
    usd = None
    if price and price[0] is not None and price[1] is not None:
        usd = 1000 * (tin * price[0] + tout * price[1]) / 1e6
    elif not getattr(namer, "paid", False):
        usd = 0.0
    return NamingResult(name, scores, top1_ci, f1_ci, 1000 * elapsed / n, tin, tout, usd, n_unclear,
                        getattr(namer, "info", {}))


# --- report ---------------------------------------------------------------------


def _f(v, pct=True):
    if v is None or v != v:
        return "n/a"
    return f"{100 * v:.1f}%" if pct else f"{v:.3f}"


def _ci(ci):
    return "n/a" if ci[0] != ci[0] else f"{100 * ci[0]:.1f} to {100 * ci[1]:.1f}"


def report_markdown(test: TestSet, dets: list[DetectionResult], nams: list[NamingResult],
                    skipped: dict[str, str], warnings: list[str]) -> str:
    lines = [f"# Benchmark: {test.name}", "",
             f"Race: {test.race or 'n/a'}; camera: {test.camera or 'n/a'}; "
             f"{len(test.images)} images, {test.n_shoes} labeled shoes.", ""]
    for w in warnings:
        lines.append(f"> Warning: {w}")
    if dets:
        lines += ["", "## Detection", "", "| Detector | AP@0.5 | 95% CI | AP@0.5:0.95 | Recall@0.5 | ms/frame |",
                  "| --- | --- | --- | --- | --- | --- |"]
        for d in sorted(dets, key=lambda d: -d.ap50 if d.ap50 == d.ap50 else 0):
            lines.append(f"| {d.name} | {_f(d.ap50)} | {_ci(d.ap50_ci)} | {_f(d.ap50_95)} | {_f(d.recall50)} | {d.ms_per_frame:.1f} |")
    if nams:
        lines += ["", "## Brand and model naming (same crops for every namer)", "",
                  "| Namer | Brand top-1 | 95% CI | Macro F1 | 95% CI | Coverage | Acc. when answered | Model top-1 | ms/crop | tokens in/out per crop | $ per 1k crops |",
                  "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        for r in sorted(nams, key=lambda r: -r.scores["brand_top1"] if r.scores["brand_top1"] == r.scores["brand_top1"] else 0):
            s = r.scores
            usd = "n/a" if r.usd_per_1k_crops is None else f"{r.usd_per_1k_crops:.2f}"
            lines.append(f"| {r.name} | {_f(s['brand_top1'])} | {_ci(r.top1_ci)} | {_f(s['brand_macro_f1'])} | {_ci(r.f1_ci)} | "
                         f"{_f(s['coverage'])} | {_f(s['accuracy_when_answered'])} | {_f(s['model_top1'])} | "
                         f"{r.ms_per_crop:.1f} | {r.tokens_in_per_crop:.0f} / {r.tokens_out_per_crop:.0f} | {usd} |")
        n = nams[0].scores["n_crops"]
        lines += ["", f"{n} crops scored ({nams[0].scores['n_with_model']} with a labeled model); "
                      f"{nams[0].n_unclear_truth} shoes labeled Unclear by people were left out."]
    if skipped:
        lines += ["", "## Not run", ""] + [f"- {k}: {v}" for k, v in skipped.items()]
    lines += ["", "Intervals overlap heavily? Call it a tie and decide on cost, speed and license."]
    return "\n".join(lines) + "\n"


def _parse_opts(pairs: list[str]) -> dict[str, dict[str, object]]:
    """--opt name.key=value -> {name: {key: value}} (numbers parsed when they look like numbers)."""
    out: dict[str, dict[str, object]] = {}
    for pair in pairs:
        key, _, value = pair.partition("=")
        name, _, opt = key.partition(".")
        if not opt or not _:
            raise SystemExit(f"--opt must look like name.key=value, got {pair!r}")
        try:
            parsed: object = float(value) if "." in value or "e" in value.lower() else int(value)
        except ValueError:
            parsed = {"true": True, "false": False}.get(value.lower(), value)
        out.setdefault(name, {})[opt] = parsed
    return out


def run(testset_path: str | Path, detectors: list[str], classifiers: list[str], out_dir: str | Path,
        options: dict[str, dict] | None = None, allow_paid: bool = False, max_crops: int | None = None,
        n_boot: int = 1000, train_set: str | Path | None = None, min_score: float = 0.0) -> dict:
    options = options or {}
    test = load_testset(testset_path)
    warnings = leakage_warnings(test, load_testset(train_set)) if train_set else []
    if not train_set:
        warnings.append("no --train-set given, so train/test overlap was not checked")
    dets, nams, skipped = [], [], {}

    for name in detectors:
        try:
            finder = load_finder(name, **options.get(name, {}))
        except (ImportError, NotImplementedError, FileNotFoundError, ValueError, TypeError) as e:
            skipped[name] = f"{type(e).__name__}: {e}"
            continue
        dets.append(run_detector(name, finder, test, n_boot, min_score))

    if classifiers:
        crops_labels, n_unclear = labeled_crops(test, max_crops)
        for name in classifiers:
            try:
                namer = load_namer(name, **options.get(name, {}))
            except (ImportError, NotImplementedError, FileNotFoundError, ValueError, TypeError) as e:
                skipped[name] = f"{type(e).__name__}: {e}"
                continue
            if getattr(namer, "paid", False) and not allow_paid:
                skipped[name] = "paid API; rerun with --allow-paid (and --max-crops for a pilot)"
                continue
            nams.append(run_namer(name, namer, crops_labels, n_unclear, n_boot))

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {
        "testset": {"name": test.name, "race": test.race, "camera": test.camera,
                    "images": len(test.images), "shoes": test.n_shoes, "path": str(testset_path)},
        "run": {"utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "python": platform.python_version(),
                "max_crops": max_crops, "bootstrap": n_boot, "options": options},
        "warnings": warnings,
        "detection": [d.__dict__ for d in dets],
        "naming": [r.__dict__ for r in nams],
        "skipped": skipped,
    }
    (out_dir / "results.json").write_text(json.dumps(results, indent=1, default=str))
    (out_dir / "report.md").write_text(report_markdown(test, dets, nams, skipped, warnings))
    return results


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("testset", help="testset.json (format in docs/BENCHMARK.md)")
    p.add_argument("--detectors", default="", help=f"comma-separated, from: {', '.join(sorted(FINDERS))}")
    p.add_argument("--classifiers", default="", help=f"comma-separated, from: {', '.join(sorted(NAMERS))}")
    p.add_argument("--opt", action="append", default=[], help="adapter option, e.g. rfdetr.weights=best.pth")
    p.add_argument("--out", default="runs/bench", help="folder for results.json and report.md")
    p.add_argument("--allow-paid", action="store_true", help="let paid API namers (claude, gpt, gemini) run")
    p.add_argument("--max-crops", type=int, default=None, help="score at most this many crops (random sample)")
    p.add_argument("--bootstrap", type=int, default=1000, help="bootstrap resamples for the intervals (0 = off)")
    p.add_argument("--train-set", default=None, help="training set in the same format, to check for leakage")
    p.add_argument("--min-score", type=float, default=0.0, help="drop detections below this score")
    a = p.parse_args(argv)
    split = lambda s: [x.strip() for x in s.split(",") if x.strip()]
    run(a.testset, split(a.detectors), split(a.classifiers), a.out, _parse_opts(a.opt), a.allow_paid,
        a.max_crops, a.bootstrap, a.train_set, a.min_score)
    print((Path(a.out) / "report.md").read_text())


if __name__ == "__main__":
    main()
