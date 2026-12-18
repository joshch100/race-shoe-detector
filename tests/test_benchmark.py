"""Benchmark metrics, the end-to-end run on the synthetic test set, and the adapters.

No real model or paid API runs here: frontier adapters get fake clients that
answer like the SDKs do, which tests our request building and parsing, not the
providers.
"""

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from make_synthetic_testset import make_testset
from shoedet.benchmark import (
    LabeledShoe, average_precision, leakage_warnings, load_testset, macro_f1, run,
)
from shoedet.boxes import Box
from shoedet.adapters.frontier import parse_answer
from shoedet.models import FINDERS, NAMERS

ROOT = Path(__file__).resolve().parents[1]


# --- fakes registered as adapters ---------------------------------------------

class JitterFinder:
    """The synthetic finder, but shifts every box by `shift` px and adds one false box per image."""

    def __init__(self, shift: float = 4.0):
        from shoedet.models import ColorBlobFinder

        self.inner, self.shift = ColorBlobFinder(), shift

    def find(self, image):
        out = [Box(b.x1 + self.shift, b.y1, b.x2 + self.shift, b.y2, b.label, b.score) for b in self.inner.find(image)]
        return out + [Box(0, 0, 10, 10, "shoe", 0.99)]


class AlwaysNike:
    brands = ["Nike", "Adidas"]

    def name_brands(self, crops):
        return [{"Nike": 0.9, "Adidas": 0.1} for _ in crops]


@pytest.fixture(scope="module")
def testset(tmp_path_factory):
    return make_testset(tmp_path_factory.mktemp("ts"), every=3)


@pytest.fixture
def fakes(monkeypatch):
    monkeypatch.setitem(FINDERS, "jitter", "test_benchmark:JitterFinder")
    monkeypatch.setitem(NAMERS, "always-nike", "test_benchmark:AlwaysNike")


# --- metrics --------------------------------------------------------------------

def gt(*boxes, ignore=False):
    return [LabeledShoe(b, "Nike", ignore=ignore) for b in boxes]


def test_ap_perfect_and_empty():
    truths = [gt((0, 0, 10, 10), (20, 0, 30, 10))]
    perfect = [[Box(0, 0, 10, 10, score=0.9), Box(20, 0, 30, 10, score=0.8)]]
    assert average_precision(perfect, truths) == (pytest.approx(1.0), 1.0)
    assert average_precision([[]], truths) == (0.0, 0.0)


def test_ap_false_positive_ranked_first():
    # FP (0.9), TP (0.8), TP (0.7): precision 0, 1/2, 2/3 at recall 0, .5, 1 -> envelope 2/3 everywhere.
    truths = [gt((0, 0, 10, 10), (20, 0, 30, 10))]
    preds = [[Box(50, 50, 60, 60, score=0.9), Box(0, 0, 10, 10, score=0.8), Box(20, 0, 30, 10, score=0.7)]]
    ap, rec = average_precision(preds, truths)
    assert ap == pytest.approx(2 / 3) and rec == 1.0


def test_ap_ignores_boxes_on_ignored_shoes_and_duplicates_count_as_fp():
    truths = [gt((0, 0, 10, 10)) + gt((40, 40, 50, 50), ignore=True)]
    preds = [[Box(40, 40, 50, 50, score=0.95), Box(0, 0, 10, 10, score=0.9)]]
    assert average_precision(preds, truths)[0] == pytest.approx(1.0)
    dup = [[Box(0, 0, 10, 10, score=0.9), Box(0, 0, 10, 10, score=0.8)]]
    assert average_precision(dup, [gt((0, 0, 10, 10))])[0] == pytest.approx(1.0)  # TP first, FP after full recall
    dup_first = [[Box(0, 0, 10, 10, score=0.9), Box(1, 0, 11, 10, score=0.95)]]
    assert average_precision(dup_first, [gt((0, 0, 10, 10))])[0] == pytest.approx(1.0)  # best-scored match wins


def test_macro_f1_weights_brands_equally():
    truth = ["Nike"] * 8 + ["Hoka"] * 2
    pred = ["Nike"] * 10
    # Nike F1 = 16/18, Hoka F1 = 0 -> mean 0.444
    assert macro_f1(truth, pred) == pytest.approx((16 / 18) / 2)
    assert macro_f1(["Nike", "Hoka"], ["Nike", "Unclear"]) == pytest.approx(0.5)


def test_parse_answer_is_forgiving_but_strict_on_brand():
    brands = ["Nike", "Hoka", "Other", "Unclear"]
    assert parse_answer('{"brand": "nike", "model": "Vaporfly 3", "confidence": 0.8}', brands) == ("Nike", "Vaporfly 3", 0.8)
    assert parse_answer('Sure! {"brand": "Hoka", "model": "", "confidence": 2}', brands) == ("Hoka", None, 1.0)
    assert parse_answer('{"brand": "Puma", "model": "", "confidence": 0.9}', brands)[0] == "Unclear"
    assert parse_answer("no json here", brands) == ("Unclear", None, 0.0)


# --- end to end on the synthetic clip ------------------------------------------

def test_benchmark_ranks_candidates_on_synthetic_testset(testset, fakes, tmp_path):
    res = run(testset, ["synthetic", "jitter"], ["synthetic", "always-nike"], tmp_path, n_boot=100)
    det = {d["name"]: d for d in res["detection"]}
    assert det["synthetic"]["ap50"] == pytest.approx(1.0) and det["synthetic"]["recall50"] == 1.0
    assert det["jitter"]["ap50"] < det["synthetic"]["ap50"]
    assert det["synthetic"]["n_shoes"] == 120

    nam = {r["name"]: r for r in res["naming"]}
    s = nam["synthetic"]["scores"]
    assert s["brand_top1"] == 1.0 and s["brand_macro_f1"] == 1.0 and s["model_top1"] == 1.0
    n = nam["always-nike"]["scores"]
    assert n["brand_top1"] == pytest.approx(0.5) and n["coverage"] == 1.0
    assert n["brand_macro_f1"] == pytest.approx((2 * 60 / (2 * 60 + 60)) / 2)  # Nike F1 2/3, Adidas 0
    assert n["model_top1"] == 0.0  # no model names given
    lo, hi = nam["always-nike"]["top1_ci"]
    assert lo <= 0.5 <= hi
    report = (tmp_path / "report.md").read_text()
    assert "| synthetic | 100.0%" in report and "jitter" in report
    assert json.loads((tmp_path / "results.json").read_text())["testset"]["images"] == 30


def test_missing_models_are_skipped_not_fatal(testset, tmp_path):
    res = run(testset, ["yolo", "rfdetr"], ["shoe-classifier", "gpt"], tmp_path, n_boot=0)
    assert set(res["skipped"]) == {"yolo", "rfdetr", "shoe-classifier", "gpt"}
    assert "AGPL" in res["skipped"]["yolo"] or "weights" in res["skipped"]["yolo"]
    assert "phase 2" in res["skipped"]["shoe-classifier"]
    assert "model" in res["skipped"]["gpt"]


def test_leakage_warning(testset, tmp_path):
    test = load_testset(testset)
    assert any("share race and camera" in w for w in leakage_warnings(test, test))
    other = make_testset(tmp_path / "other", every=10, camera="synthetic-cam-B")
    warnings = leakage_warnings(test, load_testset(other))
    assert not any("share race" in w for w in warnings)
    assert any("appear in both" in w for w in warnings)  # same frame file names


# --- frontier adapters with fake clients ------------------------------------------

ANSWER = '{"brand": "Nike", "model": "Red Racer", "confidence": 0.9}'


class FakeAnthropic:
    def __init__(self):
        self.calls = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **kw):
        self.calls.append(kw)
        return SimpleNamespace(stop_reason="end_turn", content=[SimpleNamespace(type="text", text=ANSWER)],
                               usage=SimpleNamespace(input_tokens=1000, output_tokens=50))


class FakeOpenAI:
    def __init__(self):
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kw):
        self.calls.append(kw)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=ANSWER))],
                               usage=SimpleNamespace(prompt_tokens=800, completion_tokens=40))


class FakeGemini:
    def __init__(self):
        self.calls = []
        self.models = SimpleNamespace(generate_content=self._create)

    def _create(self, **kw):
        self.calls.append(kw)
        return SimpleNamespace(text=ANSWER, usage_metadata=SimpleNamespace(prompt_token_count=600, candidates_token_count=30))


def test_paid_namers_need_allow_paid(testset, tmp_path):
    fake = FakeAnthropic()
    res = run(testset, [], ["claude"], tmp_path, options={"claude": {"client": fake}}, n_boot=0)
    assert "allow-paid" in res["skipped"]["claude"] and fake.calls == []


def test_claude_adapter_request_and_cost(testset, tmp_path):
    fake = FakeAnthropic()
    res = run(testset, [], ["claude"], tmp_path, options={"claude": {"client": fake}},
              allow_paid=True, max_crops=10, n_boot=0)
    r = res["naming"][0]
    assert len(fake.calls) == 10 and r["scores"]["n_crops"] == 10
    call = fake.calls[0]
    assert call["model"] == "claude-opus-5-5" and call["fallbacks"] == "default"
    assert call["output_config"]["format"]["type"] == "json_schema"
    assert call["messages"][0]["content"][0]["source"]["media_type"] == "image/jpeg"
    assert r["usd_per_1k_crops"] == pytest.approx(1000 * (1000 * 4 + 50 * 20) / 1e6)
    assert r["tokens_in_per_crop"] == 1000


@pytest.mark.parametrize("name,fake_cls,tokens", [("gpt", FakeOpenAI, 800), ("gemini", FakeGemini, 600)])
def test_gpt_and_gemini_adapters(testset, tmp_path, name, fake_cls, tokens):
    fake = fake_cls()
    opts = {name: {"client": fake, "model": "some-model", "price_in": 1.0, "price_out": 2.0}}
    res = run(testset, [], [name], tmp_path, options=opts, allow_paid=True, max_crops=4, n_boot=0)
    r = res["naming"][0]
    assert len(fake.calls) == 4 and r["tokens_in_per_crop"] == tokens
    assert r["scores"]["n_crops"] == 4 and r["usd_per_1k_crops"] is not None


def test_refused_crop_becomes_unclear(testset, tmp_path):
    fake = FakeAnthropic()
    fake.beta.messages.create = lambda **kw: SimpleNamespace(
        stop_reason="refusal", content=[], usage=SimpleNamespace(input_tokens=900, output_tokens=0))
    res = run(testset, [], ["claude"], tmp_path, options={"claude": {"client": fake}},
              allow_paid=True, max_crops=3, n_boot=0)
    assert res["naming"][0]["scores"]["coverage"] == 0.0


# --- license isolation ------------------------------------------------------------

def test_core_never_imports_yolo_or_model_sdks():
    code = ("import sys, shoedet, shoedet.predict, shoedet.benchmark, shoedet.models; "
            "bad = [m for m in ('ultralytics', 'torch', 'anthropic', 'openai', 'google.genai') if m in sys.modules]; "
            "print(','.join(bad))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == ""


def test_ultralytics_is_only_an_optional_extra():
    text = (ROOT / "pyproject.toml").read_text()
    core = text.split("[project.optional-dependencies]")[0]
    assert "ultralytics" not in core
    for line in text.splitlines():
        if "ultralytics" in line and "=" in line and not line.lstrip().startswith("#"):
            assert line.startswith("yolo-bench")
    for req in ("requirements.txt", "requirements-ml.txt"):
        assert "ultralytics" not in (ROOT / req).read_text()
