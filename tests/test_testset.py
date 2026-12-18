"""Label Studio exports -> testset.json -> benchmark, end to end on the synthetic clip.

The exports are built by hand in Label Studio's documented JSON format (rectangles
in percent, per-region choices sharing the box's id, uploads with a hash prefix).
"""

import json

import pytest

from make_synthetic_clip import make_clip, shoe_boxes
from shoedet.benchmark import load_testset, run
from shoedet.crops import crops_from_export
from shoedet.sample import Window, sample_windows
from shoedet.testset import build_testset, main

W, H = 320, 180


def box_task(frame_rel, boxes, flags):
    result = []
    for i, (x1, y1, x2, y2) in enumerate(boxes):
        rid = f"r{i}"
        result.append({"id": rid, "type": "rectanglelabels", "from_name": "label", "to_name": "image",
                       "original_width": W, "original_height": H,
                       "value": {"x": x1 / W * 100, "y": y1 / H * 100, "width": (x2 - x1) / W * 100,
                                 "height": (y2 - y1) / H * 100, "rotation": 0, "rectanglelabels": ["shoe"]}})
        if flags.get(i):
            result.append({"id": rid, "type": "choices", "from_name": "quality", "to_name": "image",
                           "value": {"choices": flags[i]}})
    return {"data": {"image": f"/data/local-files/?d=frames/{frame_rel}"},
            "annotations": [{"result": result, "updated_at": "2027-01-01T00:00:00Z"}]}


def brand_task(crop_name, brand, model=None, upload=True):
    result = [{"type": "choices", "from_name": "brand", "to_name": "image", "value": {"choices": [brand]}}]
    if model:
        result.append({"type": "textarea", "from_name": "model", "to_name": "image", "value": {"text": [model]}})
    ref = f"/data/upload/1/1a2b3c4d-{crop_name}" if upload else f"/data/local-files/?d=crops/{crop_name}"
    return {"data": {"image": ref}, "annotations": [{"result": result}]}


@pytest.fixture
def labeled(tmp_path):
    clip = tmp_path / "raw" / "finish.mp4"
    clip.parent.mkdir()
    make_clip(clip, seconds=3, fps=30)
    frames = tmp_path / "frames"
    rows = sample_windows(clip, frames, [Window("w1", 0.0, 1.0), Window("w2", 2.0, 2.9)], fps=1)
    tasks = []
    for r in rows:
        i = round(float(r["video_s"]) * 30)
        boxes = [tuple(b) for b in shoe_boxes(i)]
        tasks.append(box_task(r["frame"], boxes, {1: ["partly hidden"], 3: ["too blurry"]}))
    tasks.append({"data": {"image": "/data/local-files/?d=frames/w1/not_labeled_t0000.500.jpg"}, "annotations": []})
    crops = tmp_path / "crops"
    saved = crops_from_export_json(tasks, tmp_path, frames, crops)
    brands = []
    for c in saved:
        idx = int(c.stem.rsplit("_s", 1)[1])
        if idx == 2:
            continue  # one shoe per frame left without a brand
        brands.append(brand_task(c.name, "Nike" if idx < 2 else "Adidas", "vf3" if idx == 0 else None))
    return tasks, brands, frames, crops / "crops.csv", tmp_path


def crops_from_export_json(tasks, tmp_path, frames, crops):
    export = tmp_path / "boxes.json"
    export.write_text(json.dumps(tasks))
    return crops_from_export(export, frames, crops, min_size=1)


def test_build_and_benchmark(labeled):
    tasks, brands, frames, crops_csv, tmp = labeled
    out = tmp / "testsets" / "t" / "testset.json"
    # Toy shoes are 12x8 px, so lower the 12 px floor (tested on its own below).
    data = build_testset(tasks, brands, frames, crops_csv, out, "synthetic-ls", "synthetic", "cam-A", min_side=4)
    assert len(data["images"]) == 3  # the unlabeled task is left out
    im = data["images"][0]
    assert im["file"].startswith("w1/") and im["window"] == "w1" and im["time_s"] == pytest.approx(0.0, abs=0.04)
    s = im["shoes"]
    assert [x["brand"] for x in s] == ["Nike", "Nike", None, "Adidas"]
    assert s[0]["model"] == "Vaporfly 3" and s[1]["model"] is None  # alias mapped to catalog name
    assert s[1].get("partly_hidden") and not s[1].get("ignore") and s[3].get("ignore")
    assert s[0]["box"] == pytest.approx(list(shoe_boxes(0)[0]), abs=0.2)

    test = load_testset(out)
    assert all(img.path.exists() for img in test.images)
    res = run(out, ["synthetic"], ["synthetic"], tmp / "bench", n_boot=0)
    assert res["detection"][0]["ap50"] == pytest.approx(1.0)
    assert res["naming"][0]["scores"]["n_crops"] == 6  # 2 Nike per frame x 3 frames; blank and ignored left out


def test_small_boxes_are_ignored_by_default(labeled):
    tasks, brands, frames, crops_csv, tmp = labeled
    data = build_testset(tasks, brands, frames, crops_csv, tmp / "x.json", "x")
    assert all(s.get("ignore") for im in data["images"] for s in im["shoes"])


def test_bad_brand_and_orphan_labels(labeled):
    tasks, brands, frames, crops_csv, tmp = labeled
    bad = [brand_task(json.loads(json.dumps(brands[0]))["data"]["image"].rsplit("-", 1)[1], "Reebok")]
    with pytest.raises(ValueError, match="brands.txt"):
        build_testset(tasks, bad, frames, crops_csv, tmp / "x.json", "x")
    with pytest.raises(ValueError, match="no longer exist"):
        build_testset(tasks[1:], brands, frames, crops_csv, tmp / "x.json", "x")


def test_cli(labeled):
    tasks, brands, frames, crops_csv, tmp = labeled
    (tmp / "b.json").write_text(json.dumps(tasks))
    (tmp / "c.json").write_text(json.dumps(brands))
    main([str(tmp / "b.json"), str(tmp / "c.json"), str(frames), str(crops_csv), str(tmp / "ts.json"), "--name", "n"])
    assert json.loads((tmp / "ts.json").read_text())["name"] == "n"


def test_prelabel_labeler_format(tmp_path):
    from shoedet.boxes import Box
    from shoedet.prelabel import to_labeler_json

    frames = tmp_path / "races"
    drafts = {frames / "b.jpg": [Box(50, 60, 90, 80, score=0.41), Box(10, 20, 30, 40, score=0.62)],
              frames / "a.jpg": []}
    out = to_labeler_json(drafts, "races-v1", "various", "photos")
    assert out["images_dir"] == "races" and [i["file"] for i in out["images"]] == ["a.jpg", "b.jpg"]
    shoes = out["images"][1]["shoes"]
    assert [s["box"] for s in shoes] == [[10, 20, 30, 40], [50, 60, 90, 80]]
    assert all(s["draft"] and s["brand"] is None for s in shoes)


def test_benchmark_rejects_unreviewed_drafts(tmp_path):
    import json
    import pytest
    from shoedet.benchmark import load_testset

    p = tmp_path / "t.json"
    p.write_text(json.dumps({"images": [{"file": "a.jpg", "shoes": [{"box": [0, 0, 20, 20], "brand": None, "draft": True}]}]}))
    with pytest.raises(ValueError, match="never reviewed"):
        load_testset(p)
