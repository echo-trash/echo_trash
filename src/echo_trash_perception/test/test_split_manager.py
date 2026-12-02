"""Unit tests for leak-free stratified group splitting."""
from __future__ import annotations

from echo_trash_perception.dataset.schema import (
    BagPose,
    ClutterTier,
    SampleMeta,
    ViewType,
)
from echo_trash_perception.dataset.split_manager import stratified_group_split


def test_zero_scene_group_leakage_and_balanced_ratios():
    samples = []
    views = [ViewType.SCAN.value, ViewType.TOPDOWN.value, ViewType.TILTED.value]
    tiers = [ClutterTier.TIER0_ISOLATED.value, ClutterTier.TIER1_DISTRACTOR.value]
    idx = 0
    for g in range(30):
        v = views[g % len(views)]
        t = tiers[g % len(tiers)]
        for _ in range(3):
            samples.append(
                SampleMeta(
                    sample_id=f"s{idx:04d}", image_file=f"s{idx:04d}.png", width=640, height=480,
                    scene_group=f"grp_{g:03d}", door="Door_2_South", view_type=v,
                    clutter_tier=t, bag_pose=BagPose.STANDING.value,
                    n_bags=1, has_bag=True, has_gripper_in_view=True,
                )
            )
            idx += 1

    splits = stratified_group_split(samples, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, seed=42)
    assert len(splits["train"]) + len(splits["valid"]) + len(splits["test"]) == len(samples)

    g_train = {s.scene_group for s in splits["train"]}
    g_val = {s.scene_group for s in splits["valid"]}
    g_test = {s.scene_group for s in splits["test"]}

    assert g_train.isdisjoint(g_val)
    assert g_train.isdisjoint(g_test)
    assert g_val.isdisjoint(g_test)
    assert len(g_train) >= 18
    assert len(g_val) >= 3
    assert len(g_test) >= 3
