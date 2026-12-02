"""Dataset schema, format converters (COCO/YOLO/Truth), split manager, and Replicator SDG."""
from .format_converter import (
    export_dual_dataset,
    load_truth_npz,
    mask_to_polygons,
    save_truth_npz,
)
from .schema import (
    CLASS_NAMES,
    CLASS_TO_COCO_ID,
    CLASS_TO_YOLO_ID,
    BagPose,
    ClutterTier,
    SampleMeta,
    ViewType,
)
from .split_manager import stratified_group_split

__all__ = [
    "CLASS_NAMES",
    "CLASS_TO_COCO_ID",
    "CLASS_TO_YOLO_ID",
    "ViewType",
    "ClutterTier",
    "BagPose",
    "SampleMeta",
    "mask_to_polygons",
    "save_truth_npz",
    "load_truth_npz",
    "export_dual_dataset",
    "stratified_group_split",
]
