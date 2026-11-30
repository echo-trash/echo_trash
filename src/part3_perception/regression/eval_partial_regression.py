#!/usr/bin/env python3
"""부분 점군 회귀 테스트 평가기 (오프라인, Isaac Sim 불필요).

캡처 폴더(`capture_regression_suite.py` 또는 `make_synthetic_suite.py` 결과)의 샘플을 읽어
같은 봉투(에셋 × 자세)마다 다음 입력을 `grasp_planner.classify_and_extract_targets()`에 넣고 비교합니다.

  gt            : 360° 메쉬 정점 (상한선 / oracle)
  raw@<view>    : 단일 시점 부분 점군 (보정 없음)
  sym@<view>    : 단일 시점 + Part 3 시선 대칭·원 피팅·바닥 접지 보정 (PointCloudGeometryProvider 단일 시점 경로)
  fuse@a+b(+c)  : 다중 시점 융합 (PointCloudGeometryProvider 다중 시점 경로)

판정은 GT 중심 dX가 아니라 그리퍼 기준 지표로 합니다 (docs/12_PARTIAL_CLOUD_GRASP_STRATEGY.md 4-3):
  e_close  : GT 닫힘 축 방향 중심 오차   (손가락 하나가 먼저 닿아 봉투를 미는지)
  e_along  : 닫힘 축에 수직인 수평 오차   (패드 폭 안에 들어오는지)
  e_z      : 파지 높이 오차
  ang      : 닫힘 축 각도 오차 (GT 단면이 원에 가까우면 판정 제외)
  w_err    : 추정 폭 - GT 폭 (과소추정이면 pre_slide 가 좁게 열려 봉투를 침)
  morph    : 형태 분류 일치

사용 예시:
  python3 src/part3_perception/regression/eval_partial_regression.py captures/regression/default
  python3 .../eval_partial_regression.py captures/regression/default --save-baseline
  python3 .../eval_partial_regression.py captures/regression/default --baseline src/part3_perception/regression/baselines/default.json
  (베이스라인 대비 악화된 케이스가 있으면 종료 코드 1)
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO_ROOT / "src" / "part3_perception"))
sys.path.insert(0, str(REPO_ROOT / "assets" / "robot" / "mobile_manipulator" / "demo_bag_pick"))

from depth_to_pointcloud import FLOOR_MARGIN_M, voxel_downsample  # noqa: E402
from grasp_planner import GRIPPER_MAX_OPEN_M, classify_and_extract_targets  # noqa: E402
from pointcloud_geometry_provider import PointCloudGeometryProvider  # noqa: E402
from scenarios import parse_sample_name  # noqa: E402

BASELINE_DIR = HERE / "baselines"


@dataclass(frozen=True)
class Thresholds:
    e_close_m: float = 0.030
    e_along_m: float = 0.050
    e_z_m: float = 0.050
    ang_deg: float = 20.0
    w_under_m: float = 0.040       # 폭 과소추정 허용치 (w_err >= -w_under)
    axis_aniso_min: float = 1.15   # GT 단면 장/단축 비가 이보다 작으면 닫힘 축 각도 판정 제외
    # 베이스라인 비교 시 악화 판정 여유
    reg_e_close_m: float = 0.010
    reg_w_under_m: float = 0.020


@dataclass
class Result:
    group: str          # asset__pose
    method: str         # gt / raw@view / sym@view / fuse@a+b
    n_pts: int
    morph: str
    gt_morph: str
    e_close_cm: float
    e_along_cm: float
    e_z_cm: float
    ang_deg: float
    axis_defined: bool
    w_cm: float
    gt_w_cm: float
    w_err_cm: float
    passed: bool
    fail_reasons: str


# ---------------------------------------------------------------------------
# 플래너 호출 / 지표 계산
# ---------------------------------------------------------------------------
def primary_target(res: Dict) -> Tuple[np.ndarray, np.ndarray, float]:
    """플래너 후보 중 보너스가 가장 큰 대표 타겟 (위치, 닫힘 축 xy 단위벡터, 폭)."""
    t = max(res["targets"], key=lambda x: x[2])
    u = np.asarray(t[1], dtype=np.float64)[:2]
    n = np.linalg.norm(u)
    u = u / n if n > 1e-9 else np.array([1.0, 0.0])
    return np.asarray(t[0], dtype=np.float64), u, float(t[3])


def slice_anisotropy(pts: np.ndarray, z: float, half_band: float = 0.045) -> float:
    sl = pts[np.abs(pts[:, 2] - z) <= half_band]
    if len(sl) < 6:
        return 1.0
    ev = np.linalg.eigvalsh(np.cov((sl[:, :2] - sl[:, :2].mean(0)).T))
    return float(np.sqrt(max(ev[1], 1e-9) / max(ev[0], 1e-9)))


def evaluate(group: str, method: str, pts: np.ndarray, gt_res: Dict, gt_pts: np.ndarray, th: Thresholds) -> Result:
    t_gt, u_gt, w_gt = primary_target(gt_res)
    axis_defined = slice_anisotropy(gt_pts, float(t_gt[2])) >= th.axis_aniso_min

    if len(pts) < 10:
        return Result(group, method, len(pts), "none", gt_res["morphology"], np.nan, np.nan, np.nan, np.nan,
                      axis_defined, np.nan, w_gt * 100, np.nan, False, "too_few_points")

    res = classify_and_extract_targets(pts)
    t, u, w = primary_target(res)
    d = t - t_gt
    if axis_defined:
        u_perp = np.array([-u_gt[1], u_gt[0]])
        e_close = abs(float(d[:2] @ u_gt))
        e_along = abs(float(d[:2] @ u_perp))
        ang = float(np.degrees(np.arccos(np.clip(abs(float(u @ u_gt)), 0.0, 1.0))))
    else:
        # 원형 단면: 닫힘 방향이 임의이므로 수평 반경 오차를 e_close 로 사용
        e_close = float(np.linalg.norm(d[:2]))
        e_along = 0.0
        ang = 0.0
    e_z = float(d[2])
    w_err = w - w_gt

    reasons = []
    if res["morphology"] != gt_res["morphology"]:
        reasons.append("morph")
    if e_close > th.e_close_m:
        reasons.append("e_close")
    if e_along > th.e_along_m:
        reasons.append("e_along")
    if abs(e_z) > th.e_z_m:
        reasons.append("e_z")
    if axis_defined and ang > th.ang_deg:
        reasons.append("ang")
    if w_err < -th.w_under_m:
        reasons.append("w_under")
    if w > GRIPPER_MAX_OPEN_M:
        reasons.append("w_over_gripper")

    return Result(
        group, method, len(pts), res["morphology"], gt_res["morphology"],
        e_close * 100, e_along * 100, e_z * 100, ang, axis_defined,
        w * 100, w_gt * 100, w_err * 100, not reasons, ",".join(reasons),
    )


# ---------------------------------------------------------------------------
# 샘플 로딩 / 방법별 점군 생성
# ---------------------------------------------------------------------------
def load_groups(sample_dir: Path) -> Dict[str, Dict[str, Path]]:
    groups: Dict[str, Dict[str, Path]] = defaultdict(dict)
    for p in sorted(sample_dir.glob("*.npz")):
        try:
            asset, pose, view = parse_sample_name(p.stem)
        except ValueError:
            continue
        groups[f"{asset}__{pose}"][view] = p
    return dict(groups)


def load_fusions(sample_dir: Path) -> List[Tuple[str, ...]]:
    mf = sample_dir / "manifest.json"
    if mf.exists():
        return [tuple(f) for f in json.loads(mf.read_text(encoding="utf-8"))["suite"].get("fusions", [])]
    from scenarios import DEFAULT_FUSIONS

    return list(DEFAULT_FUSIONS)


def gt_cloud(npz_path: Path) -> np.ndarray:
    gt = np.load(npz_path)["gt_pts_base"].astype(np.float64)
    return voxel_downsample(gt[gt[:, 2] >= FLOOR_MARGIN_M])


def provider_cloud(paths: List[Path], symmetry_single: bool) -> np.ndarray:
    """PointCloudGeometryProvider 경로 그대로 점군 생성 (T_world_base = I)."""
    prov = PointCloudGeometryProvider()
    if len(paths) == 1 and not symmetry_single:
        # raw: 보정 없는 단일 시점
        from depth_to_pointcloud import CameraIntrinsics, extract_bag_pointcloud_in_base_link

        d = np.load(paths[0])
        intr = CameraIntrinsics.from_camera_info_k(d["K"], int(d["width"]), int(d["height"]))
        return extract_bag_pointcloud_in_base_link(d["depth_m"], d["mask"], intr, d["T_base_cam"], complete_back_symmetry=False)
    for i, p in enumerate(paths):
        prov.update_from_npz("bag", str(p), reset=(i == 0))
    return prov.get_points_in_base_link("bag", np.eye(4))


def run_eval(sample_dir: Path, th: Thresholds) -> List[Result]:
    groups = load_groups(sample_dir)
    if not groups:
        raise SystemExit(f"No samples (*.npz named asset__pose__view) in {sample_dir}")
    fusions = load_fusions(sample_dir)
    results: List[Result] = []
    for group, views in groups.items():
        any_path = next(iter(views.values()))
        gt_pts = gt_cloud(any_path)
        gt_res = classify_and_extract_targets(gt_pts)
        results.append(evaluate(group, "gt", gt_pts, gt_res, gt_pts, th))
        for vname, p in views.items():
            results.append(evaluate(group, f"raw@{vname}", provider_cloud([p], False), gt_res, gt_pts, th))
            results.append(evaluate(group, f"sym@{vname}", provider_cloud([p], True), gt_res, gt_pts, th))
        for combo in fusions:
            if all(v in views for v in combo):
                pts = provider_cloud([views[v] for v in combo], True)
                results.append(evaluate(group, "fuse@" + "+".join(combo), pts, gt_res, gt_pts, th))
    return results


# ---------------------------------------------------------------------------
# 리포트
# ---------------------------------------------------------------------------
def method_kind(method: str) -> str:
    return method.split("@")[0]


def summarize(results: List[Result]) -> Dict:
    by_kind: Dict[str, List[Result]] = defaultdict(list)
    for r in results:
        if r.method != "gt":
            by_kind[method_kind(r.method)].append(r)
    by_method: Dict[str, List[Result]] = defaultdict(list)
    for r in results:
        by_method[r.method].append(r)

    def agg(rs: List[Result]) -> Dict:
        ec = np.array([r.e_close_cm for r in rs], dtype=float)
        we = np.array([r.w_err_cm for r in rs], dtype=float)
        return {
            "n": len(rs),
            "pass_rate": float(np.mean([r.passed for r in rs])) if rs else 0.0,
            "e_close_cm_median": float(np.nanmedian(ec)) if np.isfinite(ec).any() else None,
            "e_close_cm_p90": float(np.nanpercentile(ec, 90)) if np.isfinite(ec).any() else None,
            "w_err_cm_median": float(np.nanmedian(we)) if np.isfinite(we).any() else None,
            "morph_match": float(np.mean([r.morph == r.gt_morph for r in rs])) if rs else 0.0,
        }

    return {
        "by_kind": {k: agg(v) for k, v in sorted(by_kind.items())},
        "by_method": {k: agg(v) for k, v in sorted(by_method.items())},
    }


def write_reports(results: List[Result], summary: Dict, out_dir: Path, th: Thresholds) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [asdict(r) for r in results]
    with open(out_dir / "results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    (out_dir / "summary.json").write_text(
        json.dumps({"thresholds": asdict(th), "summary": summary, "results": rows}, indent=2, ensure_ascii=False, default=float),
        encoding="utf-8",
    )

    def f(v, fmt="{:+.1f}"):
        return "-" if v is None or (isinstance(v, float) and not np.isfinite(v)) else fmt.format(v)

    lines = ["# 부분 점군 회귀 테스트 결과", "",
             f"판정 기준: e_close ≤ {th.e_close_m*100:.0f} cm, e_along ≤ {th.e_along_m*100:.0f} cm, "
             f"|e_z| ≤ {th.e_z_m*100:.0f} cm, 각도 ≤ {th.ang_deg:.0f}°, 폭 과소 ≤ {th.w_under_m*100:.0f} cm, 형태 일치", "",
             "## 방법 종류별 요약", "",
             "| 방법 | 케이스 | 통과율 | e_close 중앙값 (cm) | e_close p90 (cm) | 폭 오차 중앙값 (cm) | 형태 일치 |",
             "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for k, s in summary["by_kind"].items():
        lines.append(f"| `{k}` | {s['n']} | {s['pass_rate']*100:.0f}% | {f(s['e_close_cm_median'], '{:.1f}')} | "
                     f"{f(s['e_close_cm_p90'], '{:.1f}')} | {f(s['w_err_cm_median'])} | {s['morph_match']*100:.0f}% |")
    lines += ["", "## 케이스별 결과", "",
              "| 봉투 | 방법 | 점 | 형태 (GT) | e_close | e_along | e_z | 각도 | 폭 / GT | 판정 |",
              "| :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | :--- |"]
    for r in results:
        verdict = "PASS" if r.passed else f"FAIL ({r.fail_reasons})"
        ang = f"{r.ang_deg:.0f}°" if r.axis_defined else "원형"
        lines.append(f"| {r.group} | `{r.method}` | {r.n_pts} | {r.morph} ({r.gt_morph}) | {f(r.e_close_cm, '{:.1f}')} | "
                     f"{f(r.e_along_cm, '{:.1f}')} | {f(r.e_z_cm)} | {ang} | {f(r.w_cm, '{:.1f}')} / {r.gt_w_cm:.1f} | {verdict} |")
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_overview(results: List[Result], out_png: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    groups = sorted({r.group for r in results})
    methods = sorted({r.method for r in results}, key=lambda m: ({"gt": 0, "raw": 1, "sym": 2, "fuse": 3}[method_kind(m)], m))
    grid = np.full((len(groups), len(methods)), np.nan)
    ok = np.zeros_like(grid, dtype=bool)
    idx = {(r.group, r.method): r for r in results}
    for i, g in enumerate(groups):
        for j, m in enumerate(methods):
            r = idx.get((g, m))
            if r is not None:
                grid[i, j] = r.e_close_cm
                ok[i, j] = r.passed
    fig, ax = plt.subplots(figsize=(1.0 + 0.75 * len(methods), 1.2 + 0.45 * len(groups)), dpi=120)
    ax.imshow(np.where(ok, 0.0, 1.0), cmap="RdYlGn_r", vmin=-0.3, vmax=1.3, aspect="auto")
    for i in range(len(groups)):
        for j in range(len(methods)):
            v = grid[i, j]
            ax.text(j, i, "-" if not np.isfinite(v) else f"{v:.1f}", ha="center", va="center", fontsize=7)
    ax.set_xticks(range(len(methods)), methods, rotation=60, ha="right", fontsize=7)
    ax.set_yticks(range(len(groups)), groups, fontsize=7)
    ax.set_title("Partial-cloud regression: e_close (cm), green = PASS", fontsize=9)
    plt.tight_layout()
    plt.savefig(out_png)
    plt.close(fig)


def compare_baseline(results: List[Result], baseline_path: Path, th: Thresholds) -> List[str]:
    base = json.loads(baseline_path.read_text(encoding="utf-8"))
    base_idx = {(r["group"], r["method"]): r for r in base["results"]}
    regressions = []
    for r in results:
        b = base_idx.get((r.group, r.method))
        if b is None:
            continue
        key = f"{r.group} / {r.method}"
        if b["passed"] and not r.passed:
            regressions.append(f"{key}: PASS -> FAIL ({r.fail_reasons})")
            continue
        if np.isfinite(r.e_close_cm) and b["e_close_cm"] is not None and np.isfinite(b["e_close_cm"]):
            if r.e_close_cm - b["e_close_cm"] > th.reg_e_close_m * 100:
                regressions.append(f"{key}: e_close {b['e_close_cm']:.1f} -> {r.e_close_cm:.1f} cm")
        if np.isfinite(r.w_err_cm) and b["w_err_cm"] is not None and np.isfinite(b["w_err_cm"]):
            if b["w_err_cm"] - r.w_err_cm > th.reg_w_under_m * 100 and r.w_err_cm < 0:
                regressions.append(f"{key}: w_err {b['w_err_cm']:+.1f} -> {r.w_err_cm:+.1f} cm")
    return regressions


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sample_dir", type=Path)
    ap.add_argument("--out", type=Path, default=None, help="리포트 폴더 (기본: <sample_dir>/report)")
    ap.add_argument("--baseline", type=Path, default=None, help="비교할 베이스라인 summary.json")
    ap.add_argument("--save-baseline", action="store_true",
                    help="이번 결과를 src/part3_perception/regression/baselines/<폴더명>.json 으로 저장")
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args(argv)

    th = Thresholds()
    results = run_eval(args.sample_dir, th)
    summary = summarize(results)
    out_dir = args.out or args.sample_dir / "report"
    write_reports(results, summary, out_dir, th)
    if not args.no_plot:
        plot_overview(results, out_dir / "overview.png")

    print(f"{'method':<6} {'n':>4} {'pass':>6} {'e_close med/p90 (cm)':>22} {'w_err med (cm)':>15} {'morph':>6}")
    for k, s in summary["by_kind"].items():
        ec = "-" if s["e_close_cm_median"] is None else f"{s['e_close_cm_median']:.1f} / {s['e_close_cm_p90']:.1f}"
        we = "-" if s["w_err_cm_median"] is None else f"{s['w_err_cm_median']:+.1f}"
        print(f"{k:<6} {s['n']:>4} {s['pass_rate']*100:>5.0f}% {ec:>22} {we:>15} {s['morph_match']*100:>5.0f}%")
    gt_fail = [r for r in results if r.method == "gt" and not r.passed]
    if gt_fail:
        print(f"[WARN] GT 자기 비교 실패 {len(gt_fail)}건 — 평가기 자체를 확인하세요")
    print(f"REPORT: {out_dir / 'summary.md'}")

    if args.save_baseline:
        BASELINE_DIR.mkdir(parents=True, exist_ok=True)
        dst = BASELINE_DIR / f"{args.sample_dir.name}.json"
        dst.write_text((out_dir / "summary.json").read_text(encoding="utf-8"), encoding="utf-8")
        print(f"BASELINE SAVED: {dst}")

    if args.baseline:
        regs = compare_baseline(results, args.baseline, th)
        if regs:
            print(f"\n[REGRESSION] 베이스라인 대비 악화 {len(regs)}건:")
            for line in regs:
                print("  -", line)
            return 1
        print("\n베이스라인 대비 악화 없음")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
