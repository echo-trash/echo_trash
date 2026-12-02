"""Leak-free stratified group splitting for synthetic robotic datasets."""
from __future__ import annotations

import random
from collections import defaultdict
from typing import Dict, List, Sequence, Tuple

from .schema import SampleMeta


def stratified_group_split(
    samples: Sequence[SampleMeta],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> Dict[str, List[SampleMeta]]:
    """Split samples into train/valid/test with zero scene_group leakage.

    Groups by `scene_group` first, then stratifies groups by `(view_type, clutter_tier)`
    so every split has balanced viewpoint and clutter distributions.
    """
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("train_ratio + val_ratio + test_ratio must sum to 1.0")

    rng = random.Random(seed)

    # 1. Group samples by scene_group
    groups: Dict[str, List[SampleMeta]] = defaultdict(list)
    for s in samples:
        groups[s.scene_group].append(s)

    # 2. Bucket groups by primary stratum (view_type, clutter_tier)
    strata: Dict[Tuple[str, str], List[str]] = defaultdict(list)
    for gid, items in sorted(groups.items()):
        key = (items[0].view_type, items[0].clutter_tier)
        strata[key].append(gid)

    out: Dict[str, List[SampleMeta]] = {"train": [], "valid": [], "test": []}

    # 3. Assign groups per stratum to train/valid/test
    for key in sorted(strata.keys()):
        gids = list(strata[key])
        rng.shuffle(gids)
        n = len(gids)
        if n == 1:
            assign = [("train", gids[0])]
        elif n == 2:
            assign = [("train", gids[0]), ("test", gids[1])]
        else:
            n_val = max(1, int(round(n * val_ratio)))
            n_test = max(1, int(round(n * test_ratio)))
            n_train = max(1, n - n_val - n_test)
            while n_train + n_val + n_test > n:
                if n_val > 1:
                    n_val -= 1
                elif n_test > 1:
                    n_test -= 1
                else:
                    n_train -= 1
            assign = (
                [("train", g) for g in gids[:n_train]]
                + [("valid", g) for g in gids[n_train : n_train + n_val]]
                + [("test", g) for g in gids[n_train + n_val :]]
            )

        for split_name, gid in assign:
            for item in groups[gid]:
                item.split = split_name
                out[split_name].append(item)

    return out
