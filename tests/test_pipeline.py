"""Runs on a 3-second synthetic clip; no race footage, weights or GPU needed."""

import json

import pytest
from PIL import Image

from make_synthetic_clip import make_clip
from shoedet.boxes import Box
from shoedet.classify import UNCLEAR, vote
from shoedet.crops import crops_from_export, resolve_image
from shoedet.extract import extract_frames, time_from_name
from shoedet.split import assign_blocks, split_coco


@pytest.fixture
def clip(tmp_path):
    path = tmp_path / "raw" / "synthetic.mp4"
    boxes = make_clip(path, seconds=3, fps=30)
    return path, boxes


def test_extract_samples_at_requested_fps(clip, tmp_path):
    path, _ = clip
    frames = extract_frames(path, tmp_path / "frames", fps=5)
    assert len(frames) == 15
    gaps = [b.time_s - a.time_s for a, b in zip(frames, frames[1:])]
    assert all(abs(g - 0.2) < 0.02 for g in gaps)
    assert time_from_name(frames[3].path.name) == pytest.approx(frames[3].time_s, abs=1e-3)
    assert (tmp_path / "frames" / "manifest.csv").read_text().count("\n") == 16


def test_extract_respects_window(clip, tmp_path):
    path, _ = clip
    frames = extract_frames(path, tmp_path / "frames", fps=2, start_s=1.0, end_s=2.0)
    assert [round(f.time_s, 1) for f in frames] == [1.0, 1.5, 2.0]


def test_label_studio_round_trip():
    b = Box(10, 20, 40, 60)
    back = Box.from_label_studio(b.to_label_studio(320, 180), 320, 180)
    assert (back.x1, back.y1, back.x2, back.y2) == pytest.approx((10, 20, 40, 60))


def _fake_export(frames, boxes_by_index, fps_ratio):
    tasks = []
    for k, fr in enumerate(frames):
        i = k * fps_ratio
        result = []
        for x1, y1, x2, y2 in boxes_by_index[i]:
            v = Box(x1, y1, x2, y2).to_label_studio(320, 180)
            result.append({"type": "rectanglelabels", "original_width": 320, "original_height": 180, "value": v})
        tasks.append({"data": {"image": f"/data/local-files/?d=frames/{fr.path.name}"}, "annotations": [{"result": result}]})
    return tasks


def test_crops_from_label_studio_export(clip, tmp_path):
    path, boxes = clip
    frames = extract_frames(path, tmp_path / "frames", fps=5)
    export = tmp_path / "export.json"
    export.write_text(json.dumps(_fake_export(frames, boxes, 6)))
    crops = crops_from_export(export, tmp_path / "frames", tmp_path / "crops", pad=0.0, min_size=4)
    assert len(crops) == 15 * 4
    # First runner's shoes are red (BGR 0,0,255 in the video).
    with Image.open(crops[0]) as c:
        r, g, b = c.convert("RGB").resize((1, 1)).getpixel((0, 0))
    assert r > 150 and g < 100 and b < 100


def test_resolve_image_handles_upload_hash(tmp_path):
    (tmp_path / "clip_t0001.200.jpg").write_bytes(b"x")
    assert resolve_image("/data/upload/3/1a2b3c4d-clip_t0001.200.jpg", tmp_path).name == "clip_t0001.200.jpg"


def test_split_keeps_time_blocks_together():
    times = {f"f_t{t:09.3f}.jpg": float(t) for t in range(0, 600, 2)}
    split_of = assign_blocks(times, block_s=60)
    by_block = {}
    for name, t in times.items():
        by_block.setdefault(int(t // 60), set()).add(split_of[name])
    assert all(len(s) == 1 for s in by_block.values())
    assert set(split_of.values()) == {"train", "valid", "test"}


def test_split_coco_writes_rf_detr_layout(clip, tmp_path):
    path, _ = clip
    frames = extract_frames(path, tmp_path / "frames", fps=5)
    coco = {
        "images": [{"id": i, "file_name": f"images/{f.path.name}", "width": 320, "height": 180} for i, f in enumerate(frames)],
        "annotations": [{"id": i, "image_id": i, "category_id": 0, "bbox": [1, 1, 5, 5], "area": 25, "iscrowd": 0} for i in range(len(frames))],
        "categories": [{"id": 0, "name": "shoe"}],
    }
    (tmp_path / "coco.json").write_text(json.dumps(coco))
    counts = split_coco(tmp_path / "coco.json", tmp_path / "frames", tmp_path / "splits", block_s=0.5)
    assert sum(counts.values()) == 15 and min(counts.values()) >= 1
    for split in ("train", "valid", "test"):
        sub = json.loads((tmp_path / "splits" / split / "_annotations.coco.json").read_text())
        assert all((tmp_path / "splits" / split / img["file_name"]).exists() for img in sub["images"])


def test_vote():
    nike = {"Nike": 0.8, "Adidas": 0.2}
    assert vote([nike, nike, {"Adidas": 0.6, "Nike": 0.4}]).label == "Nike"
    assert vote([nike]).label == UNCLEAR  # too few crops
    assert vote([{"Nike": 0.5, "Hoka": 0.5}] * 4).label == UNCLEAR  # no clear winner
