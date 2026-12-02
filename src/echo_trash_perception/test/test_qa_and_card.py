"""Unit tests for QA auditor, HTML gallery, dataset card, registry, and archiver."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from echo_trash_perception.dataset.dataset_card import (
    archive_dataset_tar_gz,
    write_dataset_card,
)
from echo_trash_perception.dataset.format_converter import export_dual_dataset
from echo_trash_perception.dataset.qa_auditor import audit_dataset
from echo_trash_perception.dataset.schema import (
    BagPose,
    ClutterTier,
    SampleMeta,
    ViewType,
)


def test_qa_auditor_detects_tiny_mask_and_builds_card_and_archive(tmp_path: Path):
    ds = tmp_path / "wrist_test"
    h, w = 100, 120
    rgb = np.full((h, w, 3), 120, dtype=np.uint8)
    tiny_mask = np.zeros((h, w), dtype=bool)
    tiny_mask[10:16, 10:16] = True  # 36 px (< 120 px threshold -> flagged)

    m0 = SampleMeta(
        sample_id="f0000", image_file="f0000.png", width=w, height=h,
        scene_group="g0", door="Door_2_South", view_type=ViewType.TOPDOWN.value,
        clutter_tier=ClutterTier.TIER0_ISOLATED.value, bag_pose=BagPose.STANDING.value,
        n_bags=1, has_bag=True, has_gripper_in_view=True,
    )
    export_dual_dataset(
        out_root=ds,
        splits={"train": [m0], "valid": [], "test": []},
        raw_images={"f0000": rgb},
        raw_instances={"f0000": [("trash_bag", tiny_mask)]},
        min_area_px=10,
    )

    rep = audit_dataset(ds, min_mask_px=120, build_html=True)
    assert rep["total_images"] == 1
    assert rep["n_flagged_images"] == 1
    assert rep["scene_group_leakage"] == []
    assert (ds / "qa_report.json").is_file()
    assert (ds / "qa_gallery.html").is_file()

    arch = archive_dataset_tar_gz(ds, tmp_path / "archives", "wrist_test", "abc1234")
    assert Path(arch["archive_path"]).is_file()
    assert len(arch["sha256"]) == 64

    docs_dir = tmp_path / "docs_vtest"
    reg_path = tmp_path / "dataset_registry.json"
    md = write_dataset_card(
        dataset_dir=ds,
        docs_version_dir=docs_dir,
        registry_path=reg_path,
        repo_root=tmp_path,
        version_tag="wrist_test",
        purpose="unit test dataset",
        known_issues=["sample issue"],
        next_hypotheses=["sample fix"],
        archive_info=arch,
    )
    assert md.is_file()
    reg = json.loads(reg_path.read_text())
    assert len(reg) == 1
    assert reg[0]["version"] == "wrist_test"
    assert reg[0]["known_issues"] == ["sample issue"]
