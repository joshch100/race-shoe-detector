"""Brand classification (phase 2) and per-runner voting.

The classifier itself is a stub until phase 2. The voting is done and tested:
many blurry per-frame guesses on one tracked runner become one label, or
"Unclear" when the evidence is too thin.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

UNCLEAR = "Unclear"


@dataclass(frozen=True)
class Vote:
    label: str
    confidence: float  # share of the summed probability that went to the winner
    n_crops: int


def vote(crop_probs: list[dict[str, float]], min_crops: int = 3, min_share: float = 0.6) -> Vote:
    """Sum each brand's probability over a runner's crops and pick the winner.

    Returns Unclear when there are fewer than min_crops crops or the winner's
    share is below min_share. Crops the model itself called Unclear add nothing.
    """
    totals: dict[str, float] = defaultdict(float)
    for probs in crop_probs:
        for label, p in probs.items():
            if label != UNCLEAR:
                totals[label] += p
    n = len(crop_probs)
    if n < min_crops or not totals:
        return Vote(UNCLEAR, 0.0, n)
    label, best = max(totals.items(), key=lambda kv: kv[1])
    share = best / sum(totals.values())
    return Vote(label if share >= min_share else UNCLEAR, share, n)


def load_brands(path: str | Path = "configs/brands.txt") -> list[str]:
    return [line.strip() for line in Path(path).read_text().splitlines() if line.strip()]


class BrandClassifier:
    """Phase 2: fine-tune a small pretrained image model on the labeled crops.

    Plan: a timm or torchvision backbone at 224 px, trained on crops grouped so
    that every crop of one runner lands in the same split. Check the backbone's
    weight license before picking it.
    """

    def __init__(self, brands: list[str]):
        self.brands = brands

    def predict(self, crop_paths: list[Path]) -> list[dict[str, float]]:
        raise NotImplementedError("phase 2: train the brand classifier first")
