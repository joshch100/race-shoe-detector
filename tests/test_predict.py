"""Photo and video prediction through the swappable-model pipeline, on the synthetic clip.

The 'synthetic' backend only knows the clip's red (Nike) and white (Adidas) shoes;
these tests check the plumbing (detect, crop, track, vote, write), not a real model.
"""

import csv
import json

import cv2
import pytest

from make_synthetic_clip import RUNNERS, make_clip
from shoedet import ShoeDetector
from shoedet.boxes import Box
from shoedet.models import load_backend
from shoedet.predict import main
from shoedet.track import Tracker

FPS = 30
# Shoe colour per truth box index: runner 0 has red shoes, runner 1 white.
TRUTH_BRAND = ["Nike", "Nike", "Adidas", "Adidas"]
assert len(RUNNERS) == 2


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def nearest_truth(box: Box, truth_boxes):
    xyxy = (box.x1, box.y1, box.x2, box.y2)
    return max(range(len(truth_boxes)), key=lambda i: iou(xyxy, truth_boxes[i]))


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    path = tmp_path_factory.mktemp("raw") / "synthetic.mp4"
    return path, make_clip(path, seconds=3, fps=FPS)


@pytest.fixture(scope="module")
def det():
    return ShoeDetector.load("synthetic")


def test_photo_finds_each_shoe_and_names_it(clip, det, tmp_path):
    path, truth = clip
    cap = cv2.VideoCapture(str(path))
    for _ in range(31):
        ok, bgr = cap.read()
    cap.release()
    photo = tmp_path / "frame30.png"
    cv2.imwrite(str(photo), bgr)

    shoes = det.predict(photo)
    assert len(shoes) == 4
    for s in shoes:
        i = nearest_truth(s.box, truth[30])
        assert iou((s.box.x1, s.box.y1, s.box.x2, s.box.y2), truth[30][i]) > 0.5
        assert s.brand == TRUTH_BRAND[i]
        assert s.time_s is None and s.track is None


def test_video_gives_one_voted_brand_per_tracked_shoe(clip, det):
    path, truth = clip
    result = det.predict_video(path, fps=15)
    assert len(result.frames) == 45
    assert len(result.shoes) == 4
    for s in result.shoes:
        assert s.n_crops == 45
        assert s.first_s == pytest.approx(0.0, abs=0.01) and s.last_s > 2.8

    # Each track follows one shoe the whole way, including when the runners cross.
    followed: dict[int, set[int]] = {}
    for t, dets in result.frames:
        for tid, box in dets:
            followed.setdefault(tid, set()).add(nearest_truth(box, truth[round(t * FPS)]))
    assert all(len(v) == 1 for v in followed.values())
    brand_of = {s.track: s.brand for s in result.shoes}
    assert sorted((TRUTH_BRAND[next(iter(v))], brand_of[tid]) for tid, v in followed.items()) == sorted(
        (b, b) for b in TRUTH_BRAND
    )


def test_short_video_window_votes_unclear(clip, det):
    path, _ = clip
    shoes = det.predict_video(path, fps=15, start_s=0.0, end_s=0.1).shoes
    assert len(shoes) == 4 and all(s.n_crops == 2 and s.brand == "Unclear" for s in shoes)


def test_tracker_keeps_ids_through_a_short_gap():
    tr = Tracker(max_dist=0.75, max_gap=2)
    a = tr.update(0.0, [Box(0, 0, 10, 10)])
    b = tr.update(0.1, [Box(4, 0, 14, 10)])
    c = tr.update(0.2, [])  # missed one frame
    d = tr.update(0.3, [Box(12, 0, 22, 10)])  # where constant velocity predicts
    assert a == b == d and c == []
    e = tr.update(0.4, [Box(200, 200, 210, 210)])
    assert e != a


def test_cli_writes_csv_json_and_annotated_outputs(clip, tmp_path):
    path, _ = clip
    out = tmp_path / "out"
    main([str(path), str(out), "--fps", "15"])
    rows = list(csv.DictReader(open(out / "shoes.csv")))
    assert len(rows) == 4 and {r["brand"] for r in rows} == {"Nike", "Adidas"}
    assert json.loads((out / "shoes.json").read_text())[0]["track"] is not None
    cap = cv2.VideoCapture(str(out / "synthetic_annotated.mp4"))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 45
    cap.release()


def test_folder_of_photos(clip, det, tmp_path):
    path, _ = clip
    cap = cv2.VideoCapture(str(path))
    for i in range(3):
        ok, bgr = cap.read()
        cv2.imwrite(str(tmp_path / f"p{i}.png"), bgr)  # PNG: JPEG chroma blur can merge the toy blobs
    cap.release()
    assert len(det.predict(tmp_path)) == 12


def test_bad_inputs(det, tmp_path):
    with pytest.raises(ValueError):
        load_backend("nope")
    with pytest.raises(ValueError):
        det.predict(tmp_path / "notes.txt")
