import json
from types import SimpleNamespace

import numpy as np

from shoedet.agent_label import (ClaudeLabeler, assign_shoes, askable, catalog_text, cost, detect,
                                 labeler_drafts, parse_reply, runner_views, vote)
from shoedet.boxes import Box

BRANDS = ["Nike", "Adidas", "Asics", "Other", "Unclear"]


class FakeFinder:
    def find(self, rgb):
        return [Box(100, 50, 200, 400, label="person", score=0.9), Box(300, 60, 380, 390, label="person", score=0.8),
                Box(110, 360, 150, 390, label="shoe", score=0.6), Box(155, 365, 195, 392, label="shoe", score=0.5),
                Box(500, 10, 520, 20, label="shoe", score=0.4), Box(320, 370, 330, 375, label="shoe", score=0.4)]


def test_detect_assigns_shoes_to_runners():
    d = detect(np.zeros((480, 640, 3), np.uint8), FakeFinder())
    assert [len(r["shoes"]) for r in d["runners"]] == [2, 1]
    assert len(d["loose_shoes"]) == 1  # far from any runner
    assert askable(d["runners"][0]) and not askable(d["runners"][1])  # second runner's shoe is under 12 px


def test_shoe_in_upper_body_is_not_owned():
    owned, loose = assign_shoes([Box(0, 0, 100, 300, label="person")], [Box(40, 20, 60, 40)])
    assert not owned and len(loose) == 1


def test_runner_views_and_catalog_prompt():
    rgb = np.full((480, 640, 3), 120, np.uint8)
    runner = detect(rgb, FakeFinder())["runners"][0]
    views = runner_views(rgb, runner, runner_side=512, shoe_side=128)
    assert len(views) == 3 and max(views[0].shape[:2]) == 512 and max(views[1].shape[:2]) == 128
    assert "## Nike" in catalog_text() and "Vaporfly 3" in catalog_text()


def test_parse_reply_checks_catalog_and_brands():
    text = json.dumps({"is_runner": True, "other_person_shoes": [2], "bib": "12 34", "bib_confidence": 0.9, "shoes": [
        {"shoe": 1, "brand": "nike", "brand_confidence": 0.95, "category": "super", "model": "vaporfly 3",
         "model_confidence": 0.7, "evidence": "swoosh"},
        {"shoe": 2, "brand": "Hoka", "brand_confidence": 0.5, "category": "odd", "model": "Air Max 90",
         "model_confidence": 0.4, "evidence": ""},
        {"shoe": 9, "brand": "Nike", "brand_confidence": 1, "category": "super", "model": "", "model_confidence": 0,
         "evidence": ""}]})
    r = parse_reply(text, 2, BRANDS)
    assert r["bib"] == "1234" and [s["shoe"] for s in r["shoes"]] == [1, 2]
    a, b = r["shoes"]
    assert a["brand"] == "Nike" and a["model"] == "Vaporfly 3" and a["model_in_catalog"]
    assert b["brand"] == "Unclear" and b["model"] is None and b["category"] == "unsure"
    assert not a["other_person"] and b["other_person"] and r["is_runner"]
    assert parse_reply("no json here", 2, BRANDS)["error"] == "unreadable reply"


def _obs(image, runner, bib, shoes):
    return {"image": image, "runner": runner, "answer": {"bib": bib, "bib_confidence": 0.9 if bib else 0, "shoes": shoes}}


def _shoe(brand, conf, model=None, mconf=0.0, in_cat=True, cat="super"):
    return {"shoe": 1, "brand": brand, "brand_confidence": conf, "category": cat, "model": model,
            "model_in_catalog": in_cat, "model_confidence": mconf}


def test_vote_pools_same_bib_and_flags_doubts():
    obs = [_obs("a.jpg", 0, "101", [_shoe("Nike", 0.9, "Vaporfly 3", 0.8)]),
           _obs("b.jpg", 2, "101", [_shoe("Nike", 0.8, "Vaporfly 3", 0.9), _shoe("Adidas", 0.3)]),
           _obs("c.jpg", 0, "", [_shoe("Asics", 0.5, "Gel-Kayano 14", 0.6, in_cat=False)]),
           _obs("d.jpg", 1, "", [_shoe("Nike", 0.9), _shoe("Adidas", 0.9)]),
           {"image": "e.jpg", "runner": 0, "answer": {"bib": "", "bib_confidence": 0, "shoes": [], "error": "refused"}}]
    rows = {r["runner"]: r for r in vote(obs)}
    r = rows["bib:101"]
    assert r["images"] == ["a.jpg", "b.jpg"] and r["brand"] == "Nike" and r["model"] == "Vaporfly 3" and r["review"] == []
    c = rows["c.jpg#0"]
    assert c["model"] is None and any("not in catalog" in x for x in c["review"]) and "bib not read" in c["review"]
    assert any("low brand confidence" in x for x in c["review"])
    assert rows["d.jpg#1"]["brand"] == "Unclear" and any("disagree" in x for x in rows["d.jpg#1"]["review"])
    assert any("refused" in x for x in rows["e.jpg#0"]["review"])


def test_labeler_asks_with_cached_catalog_and_fallbacks():
    seen = {}

    def create(**kw):
        seen.update(kw)
        reply = {"bib": "7", "bib_confidence": 0.95, "shoes": [{"shoe": 1, "brand": "Asics", "brand_confidence": 0.9,
                 "category": "super", "model": "Metaspeed Sky Tokyo", "model_confidence": 0.6, "evidence": "two-tone"}]}
        return SimpleNamespace(stop_reason="end_turn", model=kw["model"],
                               content=[SimpleNamespace(type="text", text=json.dumps(reply))],
                               usage=SimpleNamespace(input_tokens=1200, output_tokens=900, cache_read_input_tokens=8000,
                                                     cache_creation_input_tokens=0))

    client = SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(create=create)))
    lab = ClaudeLabeler(client=client, brands=BRANDS)
    rgb = np.full((480, 640, 3), 120, np.uint8)
    answer, usage = lab.ask(runner_views(rgb, detect(rgb, FakeFinder())["runners"][0]))
    assert seen["fallbacks"] == "default" and seen["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert seen["output_config"]["effort"] == "medium"
    assert sum(b["type"] == "image" for b in seen["messages"][0]["content"]) == 3
    assert answer["bib"] == "7" and answer["shoes"][0]["model_in_catalog"]
    assert abs(cost(usage) - (1200 * 4 + 900 * 20 + 8000 * 0.2) / 1e6) < 1e-12


def test_labeler_drafts_hide_answers_by_default():
    det = {"a.jpg": {"runners": [{"box": [0, 0, 10, 10, 0.9], "shoes": [[1, 2, 30, 40, 0.5]]}],
                     "loose_shoes": [[50, 50, 70, 70, 0.4]]}}
    raw = {"a.jpg#0": {"answer": {"shoes": [{"shoe": 1, "brand": "Nike", "model": "Vaporfly 3"}]}}}
    hidden = labeler_drafts(det, raw, "agent", "../races")
    assert [s["brand"] for s in hidden["images"][0]["shoes"]] == [None, None]
    assert all(s["draft"] for s in hidden["images"][0]["shoes"]) and hidden["images_dir"] == "../races"
    shown = labeler_drafts(det, raw, "agent", "../races", show_answers=True)
    assert shown["images"][0]["shoes"][0]["brand"] == "Nike"


def test_vote_drops_other_peoples_shoes_and_spectators():
    other = {**_shoe("Adidas", 0.99), "other_person": True}
    obs = [_obs("a.jpg", 0, "", [_shoe("Nike", 0.9), other]),
           {"image": "b.jpg", "runner": 0, "answer": {"is_runner": False, "bib": "", "bib_confidence": 0,
                                                      "shoes": [_shoe("Hoka", 0.9)]}}]
    rows = {r["runner"]: r for r in vote(obs)}
    assert rows["a.jpg#0"]["brand"] == "Nike" and rows["a.jpg#0"]["shoes_seen"] == 1
    assert not rows["b.jpg#0"]["is_runner"] and any("spectator" in x for x in rows["b.jpg#0"]["review"])
