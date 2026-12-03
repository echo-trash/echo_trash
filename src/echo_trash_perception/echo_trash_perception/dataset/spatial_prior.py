"""Modular v2 Spatial Prior & Extreme-Case Preview specifications for Echo Trash SDG.

Kept separate from v1 collector logic so v1 reproducibility is 100% preserved
and v2 rules can be tuned or reverted cleanly via CLI flags (`--profile v2`,
`--preview-extremes`, `--max-overlap-ratio`, `--bike-prob`).
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class SpatialPriorConfig:
    """Configurable v2 corridor spatial grammar & overlap bounds."""

    # Surface-only overlap tolerance: up to 5% of smaller object's width
    max_overlap_ratio: float = 0.05

    # 1. Fire extinguisher: 1 per door near left/right side anchor with small jitter
    ext_side_offset_m: float = 0.44
    ext_inward_offset_m: float = 0.06
    ext_jitter_m: float = 0.07

    # 2. Bicycle: 1 per door (left/right), ~15% spawn prob, ±10% scale, color variants
    bike_prob: float = 0.15
    bike_scale_min: float = 0.90
    bike_scale_max: float = 1.10
    bike_side_offset_m: float = 0.58
    bike_inward_offset_m: float = 0.28

    # 3. Parcel boxes: mostly 0~1, rarely 2 (weighted), 20~50 cm width, minimal color shift
    box_count_weights: Tuple[Tuple[int, float], ...] = ((0, 0.45), (1, 0.45), (2, 0.10))
    box_width_min_m: float = 0.20
    box_width_max_m: float = 0.50

    # 4. Trash bag: 30~40 cm width, standing/fallen/leaning, mostly inside zone (slight overflow ok)
    bag_width_min_m: float = 0.30
    bag_width_max_m: float = 0.40
    bag_zone_side_max_m: float = 0.28
    bag_zone_inward_max_m: float = 0.34


# Subtle realistic bicycle frame tint variants (RGB 0..1)
BIKE_COLOR_VARIANTS: List[Tuple[float, float, float]] = [
    (0.15, 0.25, 0.55),  # navy blue
    (0.60, 0.12, 0.12),  # dark red
    (0.18, 0.20, 0.22),  # charcoal
    (0.16, 0.42, 0.24),  # forest green
    (0.75, 0.75, 0.78),  # silver
]


def min_allowed_center_dist(r_a: float, r_b: float, max_overlap_ratio: float = 0.05) -> float:
    """Minimum center-to-center distance allowing at most `max_overlap_ratio` surface overlap.

    Overlap penetration delta = max_overlap_ratio * min(2*r_a, 2*r_b).
    Prevents internal mesh interpenetration while allowing realistic surface contact / leaning.
    """
    smaller_width = 2.0 * min(float(r_a), float(r_b))
    penetration = max(0.0, float(max_overlap_ratio)) * smaller_width
    return max(0.02, (float(r_a) + float(r_b)) - penetration)


def is_overlap_valid(
    cand_xy: np.ndarray,
    cand_r: float,
    occupied: List[Tuple[np.ndarray, float]],
    max_overlap_ratio: float = 0.05,
) -> bool:
    """Return True if candidate circle satisfies the <=5% surface overlap constraint."""
    for pos, r_other in occupied:
        d_min = min_allowed_center_dist(cand_r, r_other, max_overlap_ratio)
        if float(np.linalg.norm(cand_xy - pos)) < d_min:
            return False
    return True


def sample_xy_with_overlap(
    rng: random.Random,
    center_xy: np.ndarray,
    inward_vec: np.ndarray,
    side_vec: np.ndarray,
    occupied: List[Tuple[np.ndarray, float]],
    radius: float,
    inward_range: Tuple[float, float],
    side_range: Tuple[float, float],
    max_overlap_ratio: float = 0.05,
    min_wall_clearance: float = 0.04,
    attempts: int = 80,
) -> Optional[np.ndarray]:
    """Sample XY inside corridor half-space allowing up to `max_overlap_ratio` surface overlap."""
    # Wall plane is approximately at inward = -0.22 m behind zone_xy
    min_in = max(inward_range[0], -0.22 + radius * (1.0 - max_overlap_ratio) + min_wall_clearance)
    max_in = max(min_in + 0.03, inward_range[1])
    for _ in range(attempts):
        d_in = rng.uniform(min_in, max_in)
        d_side = rng.uniform(side_range[0], side_range[1])
        cand = center_xy + inward_vec * d_in + side_vec * d_side
        if is_overlap_valid(cand, radius, occupied, max_overlap_ratio):
            return cand
    return None


def place_adjacent_at_overlap(
    anchor_xy: np.ndarray,
    anchor_r: float,
    moving_r: float,
    direction_xy: np.ndarray,
    overlap_ratio: float = 0.05,
) -> np.ndarray:
    """Place a moving object touching `anchor_xy` at exactly `overlap_ratio` surface penetration."""
    u = np.asarray(direction_xy, dtype=float)
    norm = float(np.linalg.norm(u))
    u = u / norm if norm > 1e-6 else np.array([1.0, 0.0])
    dist = min_allowed_center_dist(anchor_r, moving_r, overlap_ratio)
    return np.asarray(anchor_xy, dtype=float) + u * dist


def scale_for_target_width(base_width_m: float, target_width_m: float, default_scale: float = 1.0) -> float:
    """Compute uniform scale factor so an asset's XY width matches `target_width_m`."""
    if base_width_m <= 1e-4:
        return default_scale
    return float(target_width_m) / float(base_width_m)


# Six explicit extreme-case preview scenarios to visually verify all boundary conditions
EXTREME_PREVIEW_SPECS: List[Dict[str, object]] = [
    {
        "id": "01_overlap_5pct_bag_ext",
        "title": "1) 5% Overlap: Bag(40cm) leaning on Ext",
        "door": "Door_2_South",
        "view": "tilted",
    },
    {
        "id": "02_overlap_5pct_bag_box",
        "title": "2) 5% Overlap: Bag(35cm) leaning on Box(50cm)",
        "door": "Door_2_South",
        "view": "topdown",
    },
    {
        "id": "03_scale_min_bag_3box_spread",
        "title": "3) Min Scale: Bag(30cm) + 3x Box(20cm) spread",
        "door": "Door_1_North",
        "view": "scan",
    },
    {
        "id": "04_scale_max_bag_3box_cluster",
        "title": "4) Max Scale: Bag(40cm) + 3x Box(50cm) cluster",
        "door": "Door_1_North",
        "view": "topdown",
    },
    {
        "id": "05_bike_max_scale_color",
        "title": "5) Bike(+10% scale, wall-parallel, tint) + Ext",
        "door": "Door_3_West",
        "view": "scan",
    },
    {
        "id": "06_bag_fallen_zone_overflow",
        "title": "6) Bag(30cm) fallen + slight zone overflow",
        "door": "Door_2_South",
        "view": "topdown",
    },
]
