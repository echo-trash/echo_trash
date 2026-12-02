#!/usr/bin/env python3
"""Automated QA Auditor & Interactive HTML Gallery Generator for SDG Datasets.

Scans every frame in a collected dataset for:
  - tiny fragment masks (< min_mask_px)
  - camera-collision / over-filling masks (> max_mask_frac of image area)
  - extreme brightness (dark < 25 or overexposed > 240)
  - scene_group split leakage (must be 0)
  - class/view/tier balance summary

Outputs:
  - <dataset_dir>/qa_report.json
  - <dataset_dir>/qa_gallery.html  (browser-based visual inspection tool with filter buttons)
"""
from __future__ import annotations

import argparse
import base64
import json
from collections import Counter
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np

from echo_trash_perception.dataset.format_converter import load_truth_npz
from echo_trash_perception.dataset.schema import CLASS_NAMES


def _draw_gt_overlay(bgr: np.ndarray, masks: np.ndarray, cls_ids: List[int]) -> np.ndarray:
    palette = {
        "trash_bag": (40, 210, 40),
        "parcel_box": (30, 160, 255),
        "fire_extinguisher": (40, 40, 240),
        "bicycle": (240, 160, 30),
    }
    vis = bgr.copy()
    for m, cid in zip(masks, cls_ids):
        cname = CLASS_NAMES[cid] if 0 <= cid < len(CLASS_NAMES) else f"cls_{cid}"
        col = palette.get(cname, (200, 200, 80))
        vis[m] = (vis[m] * 0.52 + np.array(col, dtype=np.float32) * 0.48).astype(np.uint8)
        ys, xs = np.where(m)
        if len(xs) > 0:
            cv2.rectangle(vis, (int(xs.min()), int(ys.min())), (int(xs.max()), int(ys.max())), col, 2)
    return vis


def audit_dataset(
    dataset_dir: Path,
    min_mask_px: int = 120,
    max_mask_frac: float = 0.65,
    build_html: bool = True,
) -> Dict:
    """Run automated QA checks across all splits and optionally emit qa_gallery.html."""
    dataset_dir = Path(dataset_dir)
    manifest = json.loads((dataset_dir / "manifest_all.json").read_text(encoding="utf-8"))

    # 1. Check scene_group split leakage
    split_groups: Dict[str, set] = {"train": set(), "valid": set(), "test": set()}
    for row in manifest:
        split_groups.setdefault(row["split"], set()).add(row["scene_group"])
    leakage = (
        (split_groups["train"] & split_groups["valid"])
        | (split_groups["train"] & split_groups["test"])
        | (split_groups["valid"] & split_groups["test"])
    )

    class_counts = Counter()
    view_counts = Counter()
    tier_counts = Counter()
    flag_counts = Counter()
    flagged_samples: List[Dict] = []
    gallery_cards: List[str] = []

    for row in manifest:
        sp = row["split"]
        sid = row["sample_id"]
        view_counts[row["view_type"]] += 1
        tier_counts[row["clutter_tier"]] += 1

        img_p = dataset_dir / "images" / sp / row["image_file"]
        truth_p = dataset_dir / "truth" / sp / (Path(row["image_file"]).stem + ".npz")
        bgr = cv2.imread(str(img_p))
        if bgr is None:
            continue
        h, w = bgr.shape[:2]
        img_area = float(h * w)
        mean_luma = float(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).mean())

        masks, cls_ids = load_truth_npz(truth_p)
        flags: List[str] = []
        if mean_luma < 25.0:
            flags.append("too_dark")
        elif mean_luma > 240.0:
            flags.append("overexposed")

        for m, cid in zip(masks, cls_ids):
            cname = CLASS_NAMES[cid] if 0 <= cid < len(CLASS_NAMES) else f"cls_{cid}"
            class_counts[cname] += 1
            px = int(m.sum())
            if px < min_mask_px:
                flags.append(f"tiny_mask:{cname}({px}px)")
            if (px / img_area) > max_mask_frac:
                flags.append(f"huge_mask:{cname}({px / img_area:.0%})")

        for fl in flags:
            flag_counts[fl.split(":")[0]] += 1

        if flags:
            flagged_samples.append({
                "sample_id": sid,
                "split": sp,
                "view_type": row["view_type"],
                "clutter_tier": row["clutter_tier"],
                "flags": flags,
            })

        if build_html:
            ov = _draw_gt_overlay(bgr, masks, cls_ids)
            thumb = cv2.resize(ov, (320, 240), interpolation=cv2.INTER_AREA)
            _, jpg = cv2.imencode(".jpg", thumb, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
            b64 = base64.b64encode(jpg.tobytes()).decode("ascii")
            fl_str = ", ".join(flags) if flags else "OK"
            fl_cls = "flagged" if flags else "ok"
            gallery_cards.append(
                f'<div class="card {fl_cls}" data-view="{row["view_type"]}" data-tier="{row["clutter_tier"]}" data-flag="{fl_cls}">'
                f'<img src="data:image/jpeg;base64,{b64}"/>'
                f'<div class="meta"><b>{sid}</b> [{sp}] | {row["view_type"]} | {row["clutter_tier"].split("_")[0]} | {row["bag_pose"]}'
                f'<br/><span class="tag {fl_cls}">{fl_str}</span></div></div>'
            )

    report = {
        "dataset_dir": str(dataset_dir.resolve()),
        "total_images": len(manifest),
        "split_counts": {k: sum(1 for r in manifest if r["split"] == k) for k in ("train", "valid", "test")},
        "scene_group_leakage": sorted(leakage),
        "class_counts": dict(class_counts),
        "view_counts": dict(view_counts),
        "tier_counts": dict(tier_counts),
        "flag_summary": dict(flag_counts),
        "n_flagged_images": len(flagged_samples),
        "flagged_samples": flagged_samples,
    }
    (dataset_dir / "qa_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    if build_html:
        html = f"""<!doctype html><html><head><meta charset="utf-8">
<title>Echo Trash Dataset QA Gallery — {dataset_dir.name}</title>
<style>
body{{font-family:system-ui,sans-serif;background:#121417;color:#eaecef;margin:16px;}}
.bar{{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:14px;}}
button{{background:#232830;color:#fff;border:1px solid #3a4250;padding:6px 12px;border-radius:6px;cursor:pointer;}}
button:hover{{background:#344054;}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(320px,1fr));gap:10px;}}
.card{{background:#1b1f26;border:1px solid #2e3440;border-radius:8px;overflow:hidden;}}
.card.flagged{{border-color:#e05252;}}
.card img{{width:100%;display:block;}}
.meta{{padding:8px;font-size:12px;line-height:1.45;}}
.tag.ok{{color:#7ee787;}} .tag.flagged{{color:#ff7b72;font-weight:bold;}}
</style></head><body>
<h2>Dataset QA Gallery: {dataset_dir.name} ({len(manifest)} imgs, {len(flagged_samples)} flagged, leakage={len(leakage)})</h2>
<div class="bar">
  <button onclick="filt('all')">All ({len(manifest)})</button>
  <button onclick="filt('flagged')">Flagged Only ({len(flagged_samples)})</button>
  <button onclick="filt('topdown')">topdown</button>
  <button onclick="filt('scan')">scan</button>
  <button onclick="filt('tilted')">tilted</button>
  <button onclick="filt('tier3_empty')">tier3_empty</button>
</div>
<div class="grid">{''.join(gallery_cards)}</div>
<script>
function filt(k){{
  document.querySelectorAll('.card').forEach(c=>{{
    let show = (k==='all') || (k==='flagged' && c.dataset.flag==='flagged')
               || c.dataset.view===k || c.dataset.tier===k;
    c.style.display = show ? 'block' : 'none';
  }});
}}
</script></body></html>"""
        (dataset_dir / "qa_gallery.html").write_text(html, encoding="utf-8")

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit SDG dataset quality and emit qa_gallery.html")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--no-html", action="store_true")
    args = parser.parse_args()
    rep = audit_dataset(args.dataset, build_html=not args.no_html)
    print(
        f"[QA] {args.dataset.name}: total={rep['total_images']}, flagged={rep['n_flagged_images']}, "
        f"leakage={len(rep['scene_group_leakage'])}, flags={rep['flag_summary']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
