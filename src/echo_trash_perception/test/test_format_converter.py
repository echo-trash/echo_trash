"""Unit tests for dual-format dataset converter (COCO + YOLO-Seg + Truth NPZ)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from echo_trash_perception.dataset.format_converter import (
    export_dual_dataset,
    load_truth_npz,
    mask_to_polygons,
)
from echo_trash_perception.dataset.schema import (
    BagPose,
    ClutterTier,
    SampleMeta,
    ViewType,
)


def test_mask_to_polygons_and_dual_export_roundtrip(tmp_path: Path):
    h, w = 120, 160
    mask_bag = np.zeros((h, w), dtype=bool)
    mask_bag[20:60, 30:80] = True
    mask_box = np.zeros((h, w), dtype=bool)
    mask_box[70:110, 90:140] = True

    polys = mask_to_polygons(mask_bag)
    assert len(polys) == 1
    assert len(polys[0]) >= 6

    m0 = SampleMeta(
        sample_id="f0000", image_file="f0000.png", width=w, height=h,
        scene_group="g0", door="Door_2_South", view_type=ViewType.TOPDOWN.value,
        clutter_tier=ClutterTier.TIER1_DISTRACTOR.value, bag_pose=BagPose.STANDING.value,
        n_bags=1, has_bag=True, has_gripper_in_view=True,
    )
    m1 = SampleMeta(
        sample_id="f0001", image_file="f0001.png", width=w, height=h,
        scene_group="g1", door="Door_1_North", view_type=ViewType.SCAN.value,
        clutter_tier=ClutterTier.TIER3_EMPTY.value, bag_pose=BagPose.NONE.value,
        n_bags=0, has_bag=False, has_gripper_in_view=False,
    )

    rgb = np.full((h, w, 3), 128, dtype=np.uint8)
    counts = export_dual_dataset(
        out_root=tmp_path,
        splits={"train": [m0], "valid": [m1], "test": []},
        raw_images={"f0000": rgb, "f0001": rgb},
        raw_instances={"f0000": [("trash_bag", mask_bag), ("parcel_box", mask_box)], "f0001": []},
    )
    assert counts["images"] == 2
    assert counts["annotations"] == 2

    # Verify COCO JSON
    coco = json.loads((tmp_path / "coco/train/_annotations.coco.json").read_text())
    assert len(coco["images"]) == 1
    assert len(coco["annotations"]) == 2
    assert {a["category_id"] for a in coco["annotations"]} == {1, 2}

    # Verify YOLO polygon label + data.yaml
    yolo_lines = (tmp_path / "yolo/labels/train/f0000.txt").read_text().strip().splitlines()
    assert len(yolo_lines) == 2
    assert yolo_lines[0].startswith("0 ")
    assert yolo_lines[1].startswith("1 ")
    assert (tmp_path / "yolo/data.yaml").is_file()

    # Verify Truth NPZ bit-packed roundtrip
    loaded_masks, loaded_cls = load_truth_npz(tmp_path / "truth/train/f0000.npz")
    assert loaded_cls == [0, 1]
    assert np.array_equal(loaded_masks[0], mask_bag)
    assert np.array_equal(loaded_masks[1], mask_box)

    empty_masks, empty_cls = load_truth_npz(tmp_path / "truth/valid/f0001.npz")
    assert empty_cls == []
    assert empty_masks.shape == (0, h, w)
