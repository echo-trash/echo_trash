"""Canonical 4-class schema and metadata dataclasses for Echo Trash datasets."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
from typing import Dict, Tuple

# 4-class standard matching team ICD and prior RF-DETR/YOLO benchmarks
CLASS_NAMES: Tuple[str, ...] = (
    "trash_bag",
    "parcel_box",
    "fire_extinguisher",
    "bicycle",
)
CLASS_TO_YOLO_ID: Dict[str, int] = {name: i for i, name in enumerate(CLASS_NAMES)}
CLASS_TO_COCO_ID: Dict[str, int] = {name: i + 1 for i, name in enumerate(CLASS_NAMES)}
COCO_ID_TO_CLASS: Dict[int, str] = {i + 1: name for i, name in enumerate(CLASS_NAMES)}


class ViewType(str, Enum):
    """Operational camera viewpoint envelopes of the wrist-mounted D455."""
    SCAN = "scan"           # 1st-stage diagonal wrist scan
    TOPDOWN = "topdown"     # 2nd-stage vertical vision_pick observe (gripper visible)
    TILTED = "tilted"       # 2nd-stage close-range pitch_rescan


class ClutterTier(str, Enum):
    """Tiered clutter & occlusion taxonomy (GraspNet / UOAIS / TARGO aligned)."""
    TIER0_ISOLATED = "tier0_isolated"
    TIER1_DISTRACTOR = "tier1_distractor"
    TIER2_OCCLUSION = "tier2_occlusion"
    TIER3_EMPTY = "tier3_empty"


class BagPose(str, Enum):
    STANDING = "standing"
    FALLEN = "fallen"
    NONE = "none"


@dataclass
class SampleMeta:
    """Metadata attached to every collected frame for stratified split & sliced eval."""
    sample_id: str
    image_file: str
    width: int
    height: int
    scene_group: str
    door: str
    view_type: str          # ViewType value
    clutter_tier: str       # ClutterTier value
    bag_pose: str           # BagPose value
    n_bags: int
    has_bag: bool
    has_gripper_in_view: bool
    split: str = ""         # train | valid | test

    def to_dict(self) -> Dict:
        return asdict(self)
