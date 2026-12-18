"""Locally run models: RF-DETR (ours), Grounding DINO and OWLv2 (zero-shot), our shoe classifier.

Needs `pip install -e ".[ml]"`. Weights download on first use:
Grounding DINO tiny is about 0.7 GB, OWLv2 base about 0.6 GB.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..boxes import Box


def _device(device: str | None) -> str:
    import torch

    if device:
        return device
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


class RFDETRFinder:
    """Our fine-tuned RF-DETR detector (Apache 2.0 for Nano to Large)."""

    def __init__(self, weights: str | None = None, size: str = "small", threshold: float = 0.05):
        if not weights or not Path(weights).exists():
            raise FileNotFoundError(f"RF-DETR weights not found: {weights!r}; train with python -m shoedet.detect "
                                    "train, then pass --opt rfdetr.weights=<checkpoint>")
        from ..detect import load_model

        self.model = load_model(size, weights)
        self.threshold = threshold
        self.info = {"weights": str(weights), "size": size, "threshold": threshold}

    def find(self, image: np.ndarray) -> list[Box]:
        from PIL import Image

        det = self.model.predict(Image.fromarray(image), threshold=self.threshold)
        return [Box(*map(float, xyxy), label="shoe", score=float(s)) for xyxy, s in zip(det.xyxy, det.confidence)]


class GroundingDinoFinder:
    """Zero-shot boxes from a text prompt (Apache 2.0)."""

    def __init__(self, model_id: str = "IDEA-Research/grounding-dino-tiny", prompt: str = "running shoe.",
                 box_threshold: float = 0.2, text_threshold: float = 0.2, device: str | None = None):
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self.device = _device(device)
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(self.device).eval()
        self.prompt, self.box_threshold, self.text_threshold = prompt, box_threshold, text_threshold
        self.info = {"model_id": model_id, "prompt": prompt, "box_threshold": box_threshold}

    def find(self, image: np.ndarray) -> list[Box]:
        import torch
        from PIL import Image

        pil = Image.fromarray(image)
        inputs = self.processor(images=pil, text=self.prompt, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self.model(**inputs)
        # The threshold argument's name has changed across transformers versions.
        r = self.processor.post_process_grounded_object_detection(
            outputs, inputs.input_ids, threshold=self.box_threshold, text_threshold=self.text_threshold,
            target_sizes=[pil.size[::-1]])[0]
        # With a prompt like "person. running shoe." each box says which phrase it matched.
        names = r.get("text_labels", r.get("labels"))
        if names is None or not all(isinstance(t, str) for t in names):
            names = ["shoe"] * len(r["boxes"])
        return [Box(*map(float, b), label="person" if "person" in t else "shoe", score=float(s))
                for b, s, t in zip(r["boxes"], r["scores"], names)]


class Owlv2Finder:
    """Zero-shot boxes from a text query with OWLv2 (Apache 2.0)."""

    def __init__(self, model_id: str = "google/owlv2-base-patch16-ensemble", prompt: str = "a running shoe",
                 threshold: float = 0.1, device: str | None = None):
        from transformers import Owlv2ForObjectDetection, Owlv2Processor

        self.device = _device(device)
        self.processor = Owlv2Processor.from_pretrained(model_id)
        self.model = Owlv2ForObjectDetection.from_pretrained(model_id).to(self.device).eval()
        self.prompt, self.threshold = prompt, threshold
        self.info = {"model_id": model_id, "prompt": prompt, "threshold": threshold}

    def find(self, image: np.ndarray) -> list[Box]:
        import torch
        from PIL import Image

        pil = Image.fromarray(image)
        inputs = self.processor(text=[[self.prompt]], images=pil, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self.model(**inputs)
        # OWLv2 pads the image to a square, so boxes are scaled to the padded size.
        side = max(pil.size)
        r = self.processor.post_process_object_detection(outputs, threshold=self.threshold,
                                                         target_sizes=torch.tensor([[side, side]]))[0]
        h, w = image.shape[:2]
        return [Box(max(0.0, float(b[0])), max(0.0, float(b[1])), min(float(w), float(b[2])), min(float(h), float(b[3])),
                    "shoe", float(s)) for b, s in zip(r["boxes"], r["scores"])]


class TrainedShoeClassifier:
    """Our fine-tuned brand classifier (phase 2). Raises until it has been trained."""

    paid = False

    def __init__(self, weights: str | None = None):
        raise NotImplementedError("phase 2: the shoe classifier isn't trained yet (needs labeled crops)")
