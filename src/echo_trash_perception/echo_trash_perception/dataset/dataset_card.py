#!/usr/bin/env python3
"""Dataset Card, Git-Linked Registry, and Drive Archive Packager.

Links large local/Google-Drive datasets (ignored by Git) to lightweight,
Git-tracked metadata cards, sample grids, QA summaries, and known issues
under `docs/benchmark_results/`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import tarfile
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional


def _git_info(repo_root: Path) -> Dict[str, str]:
    def _run(cmd: List[str]) -> str:
        try:
            r = subprocess.run(cmd, cwd=str(repo_root), capture_output=True, text=True, check=True)
            return r.stdout.strip()
        except Exception:
            return "unknown"

    return {
        "git_sha": _run(["git", "rev-parse", "--short", "HEAD"]),
        "git_branch": _run(["git", "rev-parse", "--abbrev-ref", "HEAD"]),
        "git_subject": _run(["git", "log", "-1", "--pretty=%s"]),
    }


def archive_dataset_tar_gz(dataset_dir: Path, archive_out_dir: Path, version_tag: str, git_sha: str) -> Dict[str, str]:
    """Compress a dataset folder into `<version>_<YYYYMMDD>_<sha>.tar.gz` with SHA256 for Drive backup."""
    archive_out_dir.mkdir(parents=True, exist_ok=True)
    date_s = datetime.now().strftime("%Y%m%d")
    tar_name = f"{version_tag}_{date_s}_{git_sha}.tar.gz"
    tar_path = archive_out_dir / tar_name

    with tarfile.open(tar_path, "w:gz") as tf:
        tf.add(str(dataset_dir), arcname=dataset_dir.name)

    h = hashlib.sha256()
    with tar_path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    size_mb = tar_path.stat().st_size / (1024 * 1024)
    return {
        "archive_file": tar_name,
        "archive_path": str(tar_path.resolve()),
        "size_mb": round(size_mb, 2),
        "sha256": h.hexdigest(),
    }


def write_dataset_card(
    dataset_dir: Path,
    docs_version_dir: Path,
    registry_path: Path,
    repo_root: Path,
    version_tag: str,
    purpose: str,
    known_issues: Optional[List[str]] = None,
    next_hypotheses: Optional[List[str]] = None,
    archive_info: Optional[Dict] = None,
) -> Path:
    """Create `dataset_card.json` + `dataset_card.md` and update `dataset_registry.json`."""
    dataset_dir = Path(dataset_dir)
    docs_version_dir = Path(docs_version_dir)
    docs_version_dir.mkdir(parents=True, exist_ok=True)

    qa_path = dataset_dir / "qa_report.json"
    qa = json.loads(qa_path.read_text(encoding="utf-8")) if qa_path.is_file() else {}
    git = _git_info(repo_root)
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Copy lightweight GT sanity grid into Git-tracked docs folder so samples are always viewable
    src_grid = dataset_dir / "gt_sanity_grid.png"
    copied_grid = ""
    if src_grid.is_file():
        shutil.copy2(str(src_grid), str(docs_version_dir / "gt_sanity_grid.png"))
        copied_grid = "gt_sanity_grid.png"

    card = {
        "version": version_tag,
        "created_at": ts,
        "git": git,
        "local_dataset_dir": str(dataset_dir.resolve()),
        "purpose": purpose,
        "total_images": qa.get("total_images", 0),
        "split_counts": qa.get("split_counts", {}),
        "class_counts": qa.get("class_counts", {}),
        "view_counts": qa.get("view_counts", {}),
        "tier_counts": qa.get("tier_counts", {}),
        "qa_summary": {
            "n_flagged_images": qa.get("n_flagged_images", 0),
            "scene_group_leakage": len(qa.get("scene_group_leakage", [])),
            "flag_summary": qa.get("flag_summary", {}),
        },
        "known_issues": known_issues or [],
        "next_hypotheses": next_hypotheses or [],
        "sample_grid": copied_grid,
        "archive": archive_info or {},
    }

    (docs_version_dir / "dataset_card.json").write_text(json.dumps(card, indent=2, ensure_ascii=False), encoding="utf-8")
    (dataset_dir / "dataset_card.json").write_text(json.dumps(card, indent=2, ensure_ascii=False), encoding="utf-8")

    # Render human-readable dataset_card.md
    lines = [
        f"# Dataset Card — `{version_tag}`",
        "",
        f"- **Created**: {ts}",
        f"- **Git Ref**: `{git['git_branch']}` @ `{git['git_sha']}` ({git['git_subject']})",
        f"- **Purpose**: {purpose}",
        f"- **Total Images**: `{card['total_images']}` (`{card['split_counts']}`)",
        f"- **Scene Group Leakage**: `{card['qa_summary']['scene_group_leakage']}`",
        f"- **QA Flagged Frames**: `{card['qa_summary']['n_flagged_images']}` (`{card['qa_summary']['flag_summary']}`)",
    ]
    if archive_info:
        lines.append(f"- **Drive Archive**: `{archive_info.get('archive_file')}` ({archive_info.get('size_mb')} MB, SHA256 `{archive_info.get('sha256', '')[:12]}...`)")
    if copied_grid:
        lines.append(f"- **Sample Grid**: `{copied_grid}`")

    lines += [
        "",
        "## Distribution",
        f"- **Classes**: `{card['class_counts']}`",
        f"- **Viewpoints**: `{card['view_counts']}`",
        f"- **Clutter Tiers**: `{card['tier_counts']}`",
        "",
        "## Known Issues & QA Findings",
    ]
    for issue in (known_issues or ["None recorded yet."]):
        lines.append(f"- {issue}")

    lines += ["", "## Next-Version Hypotheses (v+1 Improvements)"]
    for hyp in (next_hypotheses or ["None recorded yet."]):
        lines.append(f"- {hyp}")

    md_path = docs_version_dir / "dataset_card.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Upsert into cumulative dataset_registry.json
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    registry: List[Dict] = []
    if registry_path.is_file():
        try:
            registry = json.loads(registry_path.read_text(encoding="utf-8"))
        except Exception:
            registry = []
    registry = [r for r in registry if r.get("version") != version_tag]
    registry.append(card)
    registry_path.write_text(json.dumps(registry, indent=2, ensure_ascii=False), encoding="utf-8")
    return md_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Write Git-tracked dataset card & optional Drive .tar.gz archive")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--docs-dir", type=Path, required=True)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--version", type=str, required=True)
    parser.add_argument("--purpose", type=str, required=True)
    parser.add_argument("--issue", action="append", default=[])
    parser.add_argument("--next-hyp", action="append", default=[])
    parser.add_argument("--archive-dir", type=Path, default=None, help="If set, create .tar.gz for Drive backup")
    args = parser.parse_args()

    arch_info = None
    if args.archive_dir is not None:
        git = _git_info(args.repo_root)
        arch_info = archive_dataset_tar_gz(args.dataset, args.archive_dir, args.version, git["git_sha"])
        print(f"[ARCHIVE] Created {arch_info['archive_file']} ({arch_info['size_mb']} MB)", flush=True)

    md = write_dataset_card(
        dataset_dir=args.dataset,
        docs_version_dir=args.docs_dir,
        registry_path=args.registry,
        repo_root=args.repo_root,
        version_tag=args.version,
        purpose=args.purpose,
        known_issues=args.issue,
        next_hypotheses=args.next_hyp,
        archive_info=arch_info,
    )
    print(f"[CARD] Saved -> {md}", flush=True)


if __name__ == "__main__":
    main()
