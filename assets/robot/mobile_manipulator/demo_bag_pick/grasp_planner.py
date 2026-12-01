# Step 2~5: 비정형 쓰레기 봉투 다중 파지 후보 생성, Pre-IK 공구 볼륨 충돌 필터, 전신 IK 스코어링 및 AMR 백오프
# - 모든 기하 연산은 단일 기준 좌표계인 AMR `base_link` 프레임(단위: m, rad)에서 수행함
# - USD 원점(pivot)에 의존하지 않고 오직 `TargetGeometryProvider`가 건네준 3D 표면 점군(Nx3)만 입력으로 받음

import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple
import numpy as np

# 받침대·컨트롤러 박스 치수는 mm_config(로봇 빌드와 같은 값)에서 읽음 → 받침대를 바꿔도 플래너가 자동으로 따라감 (11-30, jhk)
_MM_DIR = str(Path(__file__).resolve().parents[1])
if _MM_DIR not in sys.path:
    sys.path.insert(0, _MM_DIR)
import mm_config as _C  # noqa: E402


# ---------------------------------------------------------------------------
# 핵심 튜닝 파라미터 (M0609C + OnRobot 2FGP20 일자 장착 + Ranger Mini 스탠드 실측치)
# ---------------------------------------------------------------------------
GRIPPER_MAX_OPEN_M = 0.330           # 열린 그리퍼 패드 내측 안전 개방폭 (실측 0.350m - 여유 2cm)
TCP_IN_HOUSING = np.array([0.295, 0.0, 0.0], dtype=float)   # Housing 원점 기준 파지 중심(TCP) 오프셋 (m)
GRASP_PENETRATION_M = 0.015          # 변형체 봉투 파지 시 표면 중심 쪽 추가 진입 깊이 (m)

# 공구 2-박스 실측 OBB (Housing 로컬 프레임 기준: 통짜 박스 오탐 제거)
# 1) 하우징+카메라 박스: x [-0.02, 0.14], y [-0.205, 0.205], z [-0.095, 0.145]
# 2) 손가락 박스:        x [0.13, 0.355], y [-0.235, 0.235], z [-0.075, 0.075]
HOUSING_OBB_MIN = np.array([-0.020, -0.205, -0.095], dtype=float)
HOUSING_OBB_MAX = np.array([+0.140, +0.205, +0.145], dtype=float)
FINGER_OBB_MIN = np.array([+0.130, -0.235, -0.075], dtype=float)
FINGER_OBB_MAX = np.array([+0.355, +0.235, +0.075], dtype=float)

# AMR 차체 + 상부 스탠드 패딩 박스 (base_link 기준, 안전 마진 2.5~3cm 반영)
CHASSIS_AABB_MIN = np.array([-0.430, -0.300, -0.050], dtype=float)
CHASSIS_AABB_MAX = np.array([+0.415, +0.300, +0.375], dtype=float)
# 받침대 = (아래) 기둥 + 상판 0.66 x 0.46  /  (위) CS-01 컨트롤러 박스 0.49 x 0.39 + 팔 장착판 → 폭이 달라 박스 2개로 근사
#  main 의 고정값(0.68 m 받침대: x -0.235~0.21, y ±0.215, z 0.27~0.67)과 같은 규칙: 옆 여유 STAND_PAD_M, 아래는 데크 -6 cm, 위는 팔 바닥 -1 cm
STAND_PAD_M = 0.03


def _stand_boxes() -> List[Tuple[np.ndarray, np.ndarray]]:
    S = _C.STAND
    cx, cy = S.center_xy
    deck = _C.DECK_TOP_Z
    plate_top = deck + S.height
    boxes = []
    hx, hy = S.plate_size_xy[0] / 2 + STAND_PAD_M, S.plate_size_xy[1] / 2 + STAND_PAD_M
    boxes.append((np.array([cx - hx, cy - hy, deck - 0.06]), np.array([cx + hx, cy + hy, plate_top + 0.01])))
    if S.has_controller_box:
        bx, by, _ = S.controller_box_size
        hx, hy = max(bx, S.arm_plate_size_xy[0]) / 2 + STAND_PAD_M, max(by, S.arm_plate_size_xy[1]) / 2 + STAND_PAD_M
        boxes.append((np.array([cx - hx, cy - hy, plate_top]), np.array([cx + hx, cy + hy, S.top_z - 0.01])))
    return boxes


STAND_BOXES = _stand_boxes()
STAND_AABB_MIN = np.min([b[0] for b in STAND_BOXES], axis=0)   # 전체 외곽 (참고용)
STAND_AABB_MAX = np.max([b[1] for b in STAND_BOXES], axis=0)

FLOOR_CLEARANCE_PRE_M = 0.020        # 대기 포즈(T_pre)에서 공구 최저점 바닥 여유 (m)
FLOOR_CLEARANCE_GRASP_M = 0.005      # 파지 포즈(T_grasp)에서 손가락 끝 바닥 여유 (누운 봉투 허용, m)
PRE_STANDOFF_M = 0.150               # T_grasp에서 접근 반대 방향(-ax)으로 물러나는 대기 거리 (m)
HOVER_EXTRA_Z_M = 0.240              # T_pre 위쪽 안전 진입 높이 오프셋 (m)
LIFT_DELTA_Z_M = 0.300               # 파지 후 수직 인양 높이 (m)

MIN_BODY_CLEARANCE_M = 0.015         # Step 4 전신 링크·공구 <-> 차체 최소 허용 이격 거리 (m)
MAX_IK_CANDIDATES = 12               # Pre-IK 필터 통과 후보 중 실제 IK를 호출할 최대 상위 후보 수
OPTIMAL_AMR_DIST_M = 0.800           # 백오프(REPOSITION_AMR) 시 base_link 중심 ~ 봉투 중심 최적 거리 (차체 외곽 +41cm)


def _sample_box_corners_and_mids(lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    mid = 0.5 * (lo + hi)
    pts = []
    for x in (lo[0], mid[0], hi[0]):
        for y in (lo[1], hi[1]):
            for z in (lo[2], hi[2]):
                pts.append([x, y, z])
    return np.array(pts, dtype=float)


_TOOL_PTS_LOCAL = np.vstack([
    _sample_box_corners_and_mids(HOUSING_OBB_MIN, HOUSING_OBB_MAX),
    _sample_box_corners_and_mids(FINGER_OBB_MIN, FINGER_OBB_MAX),
])

# 차체·스탠드 외곽 모서리 샘플 점 (역방향 포함 검사용: 차체 모서리가 큰 공구 OBB 내부를 찌르는 경우 차단)
def _box_surface_samples(bmin: np.ndarray, bmax: np.ndarray, n: int = 4) -> np.ndarray:
    xs = np.linspace(bmin[0], bmax[0], n)
    ys = np.linspace(bmin[1], bmax[1], n)
    zs = np.linspace(bmin[2], bmax[2], n)
    grid = np.array(np.meshgrid(xs, ys, zs)).reshape(3, -1).T
    on_surf = (
        np.isclose(grid[:, 0], bmin[0]) | np.isclose(grid[:, 0], bmax[0]) |
        np.isclose(grid[:, 1], bmin[1]) | np.isclose(grid[:, 1], bmax[1]) |
        np.isclose(grid[:, 2], bmax[2])
    )
    return grid[on_surf]


_OBSTACLE_SURF_PTS = np.vstack([
    _box_surface_samples(CHASSIS_AABB_MIN, CHASSIS_AABB_MAX, 5),
] + [_box_surface_samples(lo, hi, 4) for lo, hi in STAND_BOXES])


def _aabb_signed_clearance(pts: np.ndarray, bmin: np.ndarray, bmax: np.ndarray) -> np.ndarray:
    """각 점(Nx3)에서 AABB까지의 부호 있는 거리 반환 (내부면 음수, 외부면 양수)."""
    # 외부 거리
    dx_out = np.maximum(0.0, np.maximum(bmin[0] - pts[:, 0], pts[:, 0] - bmax[0]))
    dy_out = np.maximum(0.0, np.maximum(bmin[1] - pts[:, 1], pts[:, 1] - bmax[1]))
    dz_out = np.maximum(0.0, np.maximum(bmin[2] - pts[:, 2], pts[:, 2] - bmax[2]))
    outside_dist = np.sqrt(dx_out ** 2 + dy_out ** 2 + dz_out ** 2)

    inside = (
        (pts[:, 0] >= bmin[0]) & (pts[:, 0] <= bmax[0]) &
        (pts[:, 1] >= bmin[1]) & (pts[:, 1] <= bmax[1]) &
        (pts[:, 2] >= bmin[2]) & (pts[:, 2] <= bmax[2])
    )
    if np.any(inside):
        pen_x = np.minimum(pts[:, 0] - bmin[0], bmax[0] - pts[:, 0])
        pen_y = np.minimum(pts[:, 1] - bmin[1], bmax[1] - pts[:, 1])
        pen_z = np.minimum(pts[:, 2] - bmin[2], bmax[2] - pts[:, 2])
        inside_pen = -np.minimum(pen_x, np.minimum(pen_y, pen_z))
        return np.where(inside, inside_pen, outside_dist)
    return outside_dist


def _stand_clearance(pts_base: np.ndarray) -> np.ndarray:
    """각 점에서 받침대 박스들(기둥+상판 / 컨트롤러 박스) 중 가장 가까운 것까지의 부호 있는 거리."""
    return np.min([_aabb_signed_clearance(pts_base, lo, hi) for lo, hi in STAND_BOXES], axis=0)


def body_clearance_of_points(pts_base: np.ndarray) -> float:
    """점군(base_link 기준)과 차체·스탠드 사이의 최소 이격 거리(m) 반환."""
    c1 = _aabb_signed_clearance(pts_base, CHASSIS_AABB_MIN, CHASSIS_AABB_MAX)
    c2 = _stand_clearance(pts_base)
    return float(np.min(np.minimum(c1, c2)))


def tool_pose_clearance(
    T_housing_base: np.ndarray,
    min_floor_z: float,
    finger_slide_m: float = 0.0,
) -> Tuple[bool, float]:
    """단일 Housing 포즈(base_link 기준)에서 공구 2-박스 OBB(실제 개방폭 반영)가 바닥·차체·스탠드와 안전한지 검사."""
    R = T_housing_base[:3, :3]
    p = T_housing_base[:3, 3]
    # 손가락이 finger_slide_m 만큼 오므려져 있으면 Y 반폭도 그만큼 줄어듦 (차체 근접 시 간섭 대폭 감소)
    s_in = float(np.clip(finger_slide_m, 0.0, 0.075))
    f_min = np.array([FINGER_OBB_MIN[0], FINGER_OBB_MIN[1] + s_in, FINGER_OBB_MIN[2]], dtype=float)
    f_max = np.array([FINGER_OBB_MAX[0], FINGER_OBB_MAX[1] - s_in, FINGER_OBB_MAX[2]], dtype=float)
    tool_pts = _TOOL_PTS_LOCAL if s_in < 1e-4 else np.vstack([
        _sample_box_corners_and_mids(HOUSING_OBB_MIN, HOUSING_OBB_MAX),
        _sample_box_corners_and_mids(f_min, f_max),
    ])
    pts_w = (tool_pts @ R.T) + p

    # 1. 바닥 충돌 검사
    floor_margin = float(np.min(pts_w[:, 2]) - min_floor_z)
    if floor_margin < 0.0:
        return False, floor_margin

    # 2. 공구 샘플점 -> 차체/스탠드 AABB 이격 거리
    c_body = body_clearance_of_points(pts_w)
    if c_body <= 0.0:
        return False, c_body

    # 3. 역방향 검사: 차체/스탠드 모서리 점이 2-박스 공구 OBB 내부를 관통하는지 확인
    obs_local = (_OBSTACLE_SURF_PTS - p) @ R
    in_housing = (
        (obs_local[:, 0] >= HOUSING_OBB_MIN[0]) & (obs_local[:, 0] <= HOUSING_OBB_MAX[0]) &
        (obs_local[:, 1] >= HOUSING_OBB_MIN[1]) & (obs_local[:, 1] <= HOUSING_OBB_MAX[1]) &
        (obs_local[:, 2] >= HOUSING_OBB_MIN[2]) & (obs_local[:, 2] <= HOUSING_OBB_MAX[2])
    )
    in_finger = (
        (obs_local[:, 0] >= f_min[0]) & (obs_local[:, 0] <= f_max[0]) &
        (obs_local[:, 1] >= f_min[1]) & (obs_local[:, 1] <= f_max[1]) &
        (obs_local[:, 2] >= f_min[2]) & (obs_local[:, 2] <= f_max[2])
    )
    if np.any(in_housing | in_finger):
        return False, -0.01

    return True, min(c_body, floor_margin + 0.05)


# ---------------------------------------------------------------------------
# Step 2: 형상·기울기 적응형 다중 파지 후보 생성 (Morphology-Aware Grasp Generator)
# ---------------------------------------------------------------------------
def classify_and_extract_targets(pts_base: np.ndarray) -> Dict:
    """3D 표면 점군만으로 봉투 형상(서 있음 / 넘어짐 / 흘러내림)을 분류하고 타겟 부위와 닫힘 축 추출."""
    z_min, z_max = float(np.min(pts_base[:, 2])), float(np.max(pts_base[:, 2]))
    height = max(0.05, z_max - z_min)
    centroid = np.mean(pts_base, axis=0)

    centered = pts_base - centroid
    cov3 = (centered.T @ centered) / max(1, len(pts_base) - 1)
    eigvals3, eigvecs3 = np.linalg.eigh(cov3)          # 오름차순: [0]=최소분산, [2]=주축(최대분산)
    major_axis = eigvecs3[:, 2]
    if major_axis[2] < 0:
        major_axis = -major_axis

    xy_span = np.ptp(pts_base[:, :2], axis=0)
    max_xy_width = float(np.max(xy_span))
    elong_ratio = float(np.sqrt(max(eigvals3[2], 1e-6) / max(eigvals3[1], 1e-6)))

    # 형상 분기
    if abs(float(major_axis[2])) < 0.65 and (elong_ratio > 1.25 or height < 0.78 * max_xy_width):
        morphology = "lying_elongated"
    elif max_xy_width > GRIPPER_MAX_OPEN_M * 1.15 and height < 0.26:
        morphology = "slumped_blob"
    else:
        morphology = "standing_pouch"

    targets: List[Tuple[np.ndarray, np.ndarray, float, float]] = []   # (target_xyz, closing_axis_xy, bonus, target_width_m)

    if morphology == "lying_elongated":
        # 옆으로 완전히 넘어진 봉투: 주축의 수평 투영에 수직인 방향을 닫힘 축(손가락 개폐 방향)으로 설정
        u_long = np.array([major_axis[0], major_axis[1], 0.0], dtype=float)
        un = float(np.linalg.norm(u_long))
        u_long = u_long / un if un > 1e-4 else np.array([1.0, 0.0, 0.0])
        u_close = np.array([-u_long[1], u_long[0], 0.0], dtype=float)

        for off in (0.0, -0.045, +0.045):
            c_xy = centroid[:2] + u_long[:2] * off
            # 해당 단면 근처 점들로 높이·폭 확인
            proj = (pts_base[:, :2] - c_xy) @ u_long[:2]
            band = pts_base[np.abs(proj) < 0.05]
            if len(band) < 6:
                band = pts_base
            w_short = float(np.percentile(band[:, :2] @ u_close[:2], 95) - np.percentile(band[:, :2] @ u_close[:2], 5))
            if w_short <= GRIPPER_MAX_OPEN_M:
                z_tgt = float(np.min(band[:, 2]) + 0.45 * (np.max(band[:, 2]) - np.min(band[:, 2])))
                z_tgt = max(z_tgt, FLOOR_CLEARANCE_GRASP_M + 0.085)
                targets.append((np.array([c_xy[0], c_xy[1], z_tgt]), u_close, 0.25 if off == 0.0 else 0.10, w_short))

    elif morphology == "slumped_blob":
        # 흘러내린 비정형: 상단 30% 능선(Ridge) 영역에서 핀치 파지(Pinch Grasp) 후보 추출
        top_pts = pts_base[pts_base[:, 2] >= z_min + 0.68 * height]
        if len(top_pts) < 6:
            top_pts = pts_base
        c2 = np.mean(top_pts[:, :2], axis=0)
        cov2 = np.cov((top_pts[:, :2] - c2).T) if len(top_pts) > 2 else np.eye(2)
        ev2, evec2 = np.linalg.eigh(cov2)
        u_min = np.array([evec2[0, 0], evec2[1, 0], 0.0], dtype=float)
        z_tgt = max(float(np.mean(top_pts[:, 2])) - 0.02, FLOOR_CLEARANCE_GRASP_M + 0.09)
        targets.append((np.array([c2[0], c2[1], z_tgt]), u_min, 0.20, 0.24))

    else:
        # 서 있는 만두/봉투형: Z-Slicing으로 개방폭 이내이면서 두툼한 몸통 중앙(32~42% 높이) 최우선 탐색
        for frac, bonus in ((0.32, 0.65), (0.39, 0.50), (0.46, 0.30)):
            z_c = z_min + frac * height
            sl = pts_base[np.abs(pts_base[:, 2] - z_c) <= 0.045]
            if len(sl) < 6:
                continue
            c2 = np.mean(sl[:, :2], axis=0)
            cov2 = np.cov((sl[:, :2] - c2).T) if len(sl) > 2 else np.eye(2)
            _, evec2 = np.linalg.eigh(cov2)
            # 높이당 최소 폭 방향(col 0) 대표 1개만 등록해 다중 높이 후보 확보
            u_ax = np.array([evec2[0, 0], evec2[1, 0], 0.0], dtype=float)
            span = sl[:, :2] @ u_ax[:2]
            width = float(np.percentile(span, 96) - np.percentile(span, 4))
            if width <= GRIPPER_MAX_OPEN_M:
                z_tgt = max(z_c, FLOOR_CLEARANCE_GRASP_M + 0.09)
                targets.append((np.array([c2[0], c2[1], z_tgt]), u_ax, bonus + 0.10, width))

    # 폴백: 슬라이스가 모두 넓더라도 상단 중앙 최소 폭 방향으로 최소 1개 후보 보장
    if not targets:
        c2 = centroid[:2]
        cov2 = np.cov((pts_base[:, :2] - c2).T) if len(pts_base) > 2 else np.eye(2)
        _, evec2 = np.linalg.eigh(cov2)
        u_min = np.array([evec2[0, 0], evec2[1, 0], 0.0], dtype=float)
        z_tgt = max(z_min + 0.55 * height, FLOOR_CLEARANCE_GRASP_M + 0.095)
        targets.append((np.array([c2[0], c2[1], z_tgt]), u_min, 0.0, 0.28))

    return {
        "morphology": morphology,
        "centroid": centroid,
        "z_min": z_min,
        "z_max": z_max,
        "height": height,
        "max_xy_width": max_xy_width,
        "major_axis": major_axis,
        "targets": targets,
    }


def _make_housing_pose_from_axes(
    tcp_pos: np.ndarray,
    approach_dir: np.ndarray,
    closing_hint: np.ndarray,
) -> Optional[np.ndarray]:
    """접근 축(+X)과 닫힘 축(Y) 힌트로 상단 카메라(+Z)가 위를 향하는 정규직교 Housing 변환행렬 생성."""
    x_ax = approach_dir / max(1e-8, float(np.linalg.norm(approach_dir)))
    y_ax = closing_hint - np.dot(closing_hint, x_ax) * x_ax
    yn = float(np.linalg.norm(y_ax))
    if yn < 1e-4:
        return None
    y_ax = y_ax / yn
    z_ax = np.cross(x_ax, y_ax)
    # 그리퍼 180° 대칭성 활용: 상단 D455 카메라(+Z)가 항상 위쪽 반구(z >= 0)를 향하도록 부호 선택
    if z_ax[2] < 0.0:
        y_ax = -y_ax
        z_ax = -z_ax
    T = np.eye(4, dtype=float)
    T[:3, :3] = np.column_stack([x_ax, y_ax, z_ax])
    T[:3, 3] = tcp_pos - T[:3, :3] @ TCP_IN_HOUSING
    return T


def generate_grasp_candidates(pts_base: np.ndarray) -> Tuple[List[Dict], Dict]:
    """점군으로부터 25~50개의 다중 파지 포즈 후보군(T_grasp, T_pre) 생성."""
    info = classify_and_extract_targets(pts_base)
    morph = info["morphology"]
    cands: List[Dict] = []

    # 상위 핵심 타겟 2개만 사용해 후보군을 30~50개 규모(연산 ~5ms)로 유지
    selected_targets = sorted(info["targets"], key=lambda x: x[2], reverse=True)[:2]
    for tgt_pos, u_close, tgt_bonus, tgt_width in selected_targets:
        # 봉투 실제 단면 폭 + 여유 5cm만큼만 손가락을 벌림 (최대 0.35m에서 불필요하게 튀어나온 폭 제거)
        pre_slide_m = float(np.clip((0.350 - (tgt_width + 0.055)) * 0.5, 0.0, 0.055))
        # 차체 중심 -> 타겟 수평 방향 (외곽 방향 기준선)
        out_xy = np.array([tgt_pos[0], tgt_pos[1], 0.0], dtype=float)
        on = float(np.linalg.norm(out_xy))
        out_dir = out_xy / on if on > 1e-4 else np.array([1.0, 0.0, 0.0])

        if morph == "lying_elongated":
            # 넘어진 봉투: 수직 하향(Top-Down) 우선 + 거리가 멀 때(0.8~0.95m) 리치 확보용 대각선(44°, 54°) 포함
            pitch_list_deg = (68.0, 78.0, 86.0, 54.0, 44.0)
            yaw_offs_deg = (0.0, +20.0, -20.0)
            close_variants = [u_close]
        else:
            # 서 있는 봉투 / 비정형: 몸통을 옆-위 대각선(45~65°)으로 자연스럽게 감싸 쥐는 각도 위주
            pitch_list_deg = (46.0, 56.0, 66.0, 38.0)
            yaw_offs_deg = (0.0, +24.0, -24.0, +45.0, -45.0)
            perp_out = np.array([-out_dir[1], out_dir[0], 0.0], dtype=float)
            close_variants = [u_close] if abs(float(np.dot(u_close[:2], perp_out[:2]))) > 0.85 else [u_close, perp_out]

        for y_off_deg in yaw_offs_deg:
            cy, sy = np.cos(np.radians(y_off_deg)), np.sin(np.radians(y_off_deg))
            horiz_dir = np.array([cy * out_dir[0] - sy * out_dir[1], sy * out_dir[0] + cy * out_dir[1], 0.0])
            for pitch_deg in pitch_list_deg:
                cp, sp = np.cos(np.radians(pitch_deg)), np.sin(np.radians(pitch_deg))
                ax = horiz_dir * cp + np.array([0.0, 0.0, -sp])
                tcp_grasp = tgt_pos + ax * GRASP_PENETRATION_M

                for c_idx, c_hint in enumerate(close_variants):
                    T_grasp = _make_housing_pose_from_axes(tcp_grasp, ax, c_hint)
                    if T_grasp is None:
                        continue
                    T_pre = T_grasp.copy()
                    T_pre[:3, 3] = T_grasp[:3, 3] - ax * PRE_STANDOFF_M

                    cands.append({
                        "T_grasp": T_grasp,
                        "T_pre": T_pre,
                        "tcp_grasp": tcp_grasp,
                        "tcp_pre": tcp_grasp - ax * PRE_STANDOFF_M,
                        "ax": ax,
                        "pitch_deg": pitch_deg,
                        "yaw_off_deg": y_off_deg,
                        "pre_slide_m": pre_slide_m,
                        "bonus": tgt_bonus + (0.05 if c_idx == 0 else 0.0) - 0.002 * abs(y_off_deg),
                    })
    return cands, info


# ---------------------------------------------------------------------------
# Step 3: 거리 연동 접근 원뿔 & 실행 전 고속 기하 충돌 필터 (Pre-IK Safety Filter)
# ---------------------------------------------------------------------------
# 주변 환경 장애물 (11-30): 문·벽·지난번 닿았던 곳. 원래 필터는 차체·바닥·스탠드만 봐서 문 쪽 접근도 통과 → 그리퍼가 문에 걸림
#   pick_place_bags 가 월드 AABB 목록 [(min xyz, max xyz)] 로 채움. 비어 있으면 예전과 동일
ENV_BOXES_WORLD: List[Tuple[np.ndarray, np.ndarray]] = []
ENV_CLEARANCE_M = 0.08          # 공구 중심선 → 장애물 최소 거리 (손가락 반폭 ~0.05 m + 여유 0.03 m)
ENV_TOOL_BACK_M = (0.0, 0.12, 0.24)   # TCP 에서 손목 쪽(-ax)으로 검사할 점 (손가락 끝 → 하우징)
# 벽을 아는 파지 (11-30 사용자 승인): 문2·문1 에서 손가락 한쪽이 벽 쪽에 닿음 (140 N vs 0 N) → 중심선만 보던 검사 확장
ENV_FINGER_CLEARANCE_M = 0.03   # 벌린 손가락(양쪽 패드 바깥) → 장애물 최소 거리
ENV_FINGER_HALF_THICK_M = 0.015 # 패드 두께 절반 (손가락 바깥면 = 패드 중심 + 이것)
ENV_ARM_CLEARANCE_M = 0.06      # 팔 링크 중심선 → 장애물 (링크 반경 ~0.05 + 여유)
ENV_SCORE_W = 1.5               # 장애물과 멀수록 가점 (최대 ENV_SCORE_CAP_M 까지)
ENV_SCORE_CAP_M = 0.12


def _env_min_clearance(Pw: np.ndarray) -> float:
    """월드 점들 → ENV_BOXES_WORLD 최소 거리 (상자 안이면 음수). 상자가 없으면 큰 값"""
    if not ENV_BOXES_WORLD or len(Pw) == 0:
        return 999.0
    return min(float(np.min(_aabb_signed_clearance(Pw, np.asarray(lo), np.asarray(hi)))) for lo, hi in ENV_BOXES_WORLD)


def _finger_points(T_housing: np.ndarray, slide_m: float) -> np.ndarray:
    """벌린 두 손가락 바깥면 점 (손가락 끝 ~ 뿌리), base 좌표. 손가락은 닫힘 축(Housing Y) 양쪽"""
    ax, y_ax = T_housing[:3, 0], T_housing[:3, 1]
    tcp = T_housing[:3, :3] @ TCP_IN_HOUSING + T_housing[:3, 3]
    half = (0.350 - 2.0 * max(0.0, slide_m)) / 2.0 + ENV_FINGER_HALF_THICK_M
    pts = []
    for sgn in (-1.0, 1.0):
        for b in (-0.02, 0.04, 0.10):                 # 손가락 끝(앞 2 cm) ~ 뿌리
            pts.append(tcp + sgn * y_ax * half - ax * b)
    return np.asarray(pts)


def _env_clearance(c: Dict, T_world_base: np.ndarray) -> float:
    """후보의 접근 경로(T_pre → T_grasp)와 공구 몸통 점들이 환경 장애물과 떨어진 최소 거리 (월드)."""
    pts = []
    for s_ in (0.0, 0.5, 1.0):
        p0 = c["T_pre"][:3, 3] + (c["T_grasp"][:3, 3] - c["T_pre"][:3, 3]) * s_
        for b in ENV_TOOL_BACK_M:
            pts.append(p0 - c["ax"] * b)
    P = np.asarray(pts)
    Pw = (T_world_base[:3, :3] @ P.T).T + T_world_base[:3, 3]
    return _env_min_clearance(Pw)


def _env_finger_clearance(c: Dict, T_world_base: np.ndarray) -> float:
    """접근 경로(T_pre → T_grasp) 동안 벌린 손가락 바깥면 → 장애물 최소 거리 (월드)"""
    P = []
    for s_ in (0.0, 0.5, 1.0):
        T_s = c["T_pre"].copy()
        T_s[:3, 3] = c["T_pre"][:3, 3] + (c["T_grasp"][:3, 3] - c["T_pre"][:3, 3]) * s_
        P.append(_finger_points(T_s, c.get("pre_slide_m", 0.0)))
    P = np.vstack(P)
    return _env_min_clearance((T_world_base[:3, :3] @ P.T).T + T_world_base[:3, 3])


def _env_arm_clearance(Ts_arm_in_base: List[np.ndarray], T_world_base: np.ndarray) -> float:
    """팔 링크(link_2 ~ Housing) 중심선 점 → 장애물 최소 거리 (월드)"""
    pts = []
    for i0, i1 in ((2, 3), (3, 4), (4, 5), (5, 6), (6, 8)):
        p0, p1 = Ts_arm_in_base[i0][:3, 3], Ts_arm_in_base[i1][:3, 3]
        for a in (0.0, 0.33, 0.67, 1.0):
            pts.append(p0 + (p1 - p0) * a)
    P = np.asarray(pts)
    return _env_min_clearance((T_world_base[:3, :3] @ P.T).T + T_world_base[:3, 3])


def pre_ik_safety_filter(cands: List[Dict], T_world_base: Optional[np.ndarray] = None) -> Tuple[List[Dict], Dict]:
    """IK 호출 전 거리 연동 접근 원뿔과 전체 공구 OBB 스윕 볼륨으로 차체·바닥 충돌 후보를 고속 제거.
    T_world_base 를 주면 ENV_BOXES_WORLD(문·벽·닿았던 곳)와 가까운 접근도 제거."""
    passed: List[Dict] = []
    reject_counts = {"cone": 0, "swept_obb": 0, "env": 0}

    for c in cands:
        p_tgt = c["tcp_grasp"]
        ax = c["ax"]

        # 1. 거리 연동 접근 원뿔 (Distance-Adaptive Approach Cone)
        # 패딩된 차체 외곽선으로부터 타겟까지의 수평 거리 r 계산
        r = float( _aabb_signed_clearance(p_tgt.reshape(1, 3),
                                          np.array([CHASSIS_AABB_MIN[0], CHASSIS_AABB_MIN[1], -10.0]),
                                          np.array([CHASSIS_AABB_MAX[0], CHASSIS_AABB_MAX[1], +10.0]))[0] )
        # 가까울수록 수직 하향([0,0,-1]) 기준 허용 기울기 축소: r=0 -> 최대 26° 기울기(pitch>=64°), r>=0.40m -> 최대 56°(pitch>=34°)
        max_tilt_deg = float(np.clip(26.0 + 75.0 * max(0.0, r), 26.0, 56.0))
        tilt_from_down_deg = float(np.degrees(np.arccos(np.clip(-ax[2], -1.0, 1.0))))
        if tilt_from_down_deg > max_tilt_deg:
            reject_counts["cone"] += 1
            continue

        # 그리퍼 뒤통수(-ax)가 차체 상공 중심 쪽으로 과도하게 눕는 방향 차단
        to_car_xy = -p_tgt[:2]
        tn = float(np.linalg.norm(to_car_xy))
        if tn > 1e-4 and r < 0.28:
            back_into_car = float(np.dot(-ax[:2], to_car_xy / tn))
            if back_into_car > 0.55 and tilt_from_down_deg > 35.0:
                reject_counts["cone"] += 1
                continue

        # 2. 전체 공구 OBB 스윕 볼륨(T_pre -> T_grasp) 바닥·차체·스탠드 간섭 검사
        T_pre, T_grasp = c["T_pre"], c["T_grasp"]
        min_clr = 999.0
        swept_ok = True
        for s in (0.0, 0.35, 0.70, 1.0):
            T_s = T_pre.copy()
            T_s[:3, 3] = T_pre[:3, 3] + (T_grasp[:3, 3] - T_pre[:3, 3]) * s
            floor_req = FLOOR_CLEARANCE_PRE_M * (1.0 - s) + FLOOR_CLEARANCE_GRASP_M * s
            ok_s, clr_s = tool_pose_clearance(T_s, floor_req, finger_slide_m=c.get("pre_slide_m", 0.0))
            if not ok_s:
                swept_ok = False
                break
            min_clr = min(min_clr, clr_s)

        if not swept_ok:
            reject_counts["swept_obb"] += 1
            continue

        # 3. 환경 장애물 (문·벽·닿았던 곳)
        if ENV_BOXES_WORLD and T_world_base is not None:
            if _env_clearance(c, T_world_base) < ENV_CLEARANCE_M:
                reject_counts["env"] += 1
                continue
            f_clr = _env_finger_clearance(c, T_world_base)
            if f_clr < ENV_FINGER_CLEARANCE_M:            # 벌린 손가락이 벽·문에 걸림 (봉투와 벽 사이로 들어가는 방향)
                reject_counts["env_finger"] = reject_counts.get("env_finger", 0) + 1
                continue
            c["env_clr"] = f_clr

        c["pre_ik_clearance"] = min_clr
        # 사전 정렬 점수: 차체 여유 거리 + 적정 수직성 + 형상 보너스
        c["pre_score"] = 2.0 * min(min_clr, 0.14) + 0.25 * (-ax[2]) + c["bonus"]
        passed.append(c)

    passed.sort(key=lambda x: x["pre_score"], reverse=True)
    return passed, reject_counts


# ---------------------------------------------------------------------------
# Step 4 & 5: 전신 충돌 검증 IK, 다중 기준 스코어링 및 도달 불가 시 AMR 백오프 산출
# ---------------------------------------------------------------------------
def _arm_links_clearance_in_base(Ts_arm_in_base: List[np.ndarray]) -> float:
    """팔 링크(link_2 ~ Housing) 선분 샘플 점들과 차체·스탠드 사이의 최소 이격 거리(m) 계산."""
    seg_pts = []
    # CHAIN 인덱스: 2=link_2, 3=link_3, 4=link_4, 5=link_5, 6=link_6, 8=Housing
    pairs = ((2, 3), (3, 4), (4, 5), (5, 6), (6, 8))
    for i0, i1 in pairs:
        p0 = Ts_arm_in_base[i0][:3, 3]
        p1 = Ts_arm_in_base[i1][:3, 3]
        for alpha in (0.25, 0.5, 0.75, 1.0):
            seg_pts.append(p0 + (p1 - p0) * alpha)
    pts_arr = np.array(seg_pts, dtype=float)
    # link_2/3 하단은 스탠드 상판과 연결되어 있으므로 차체 범퍼 박스와의 이격 + link_4 이후 스탠드 이격 검사
    c_chassis = _aabb_signed_clearance(pts_arr, CHASSIS_AABB_MIN, CHASSIS_AABB_MAX)
    pts_distal = pts_arr[4:]   # link_3 끝단 ~ Housing
    c_stand = _stand_clearance(pts_distal)
    return float(min(np.min(c_chassis), np.min(c_stand)))


def select_best_grasp_with_ik(
    passed_cands: List[Dict],
    T_base_arm: np.ndarray,
    fk_fn: Callable[[np.ndarray, np.ndarray], List[np.ndarray]],
    ik_fn: Callable[[np.ndarray, np.ndarray, np.ndarray, int], Tuple[np.ndarray, bool, np.ndarray]],
    q_current: np.ndarray,
    q_seed_hint: Optional[np.ndarray] = None,
    iters: int = 70,
    T_world_base: Optional[np.ndarray] = None,
    reject_counts: Optional[Dict] = None,
) -> Optional[Dict]:
    """Pre-IK 필터를 통과한 상위 후보들에 대해 (T_pre, T_grasp) 쌍 IK 및 직선 경로 전신 충돌 검증 후 1순위 반환.
    T_world_base 를 주면 팔 링크·손가락이 벽·문·장애물(ENV_BOXES_WORLD)과 떨어졌는지도 하강·들어올림 내내 검사."""
    use_env = bool(ENV_BOXES_WORLD) and T_world_base is not None
    rc = reject_counts if reject_counts is not None else {}
    best_sol: Optional[Dict] = None
    best_total_score = -1e9

    # 다양한 시작 시드 (팔꿈치 위쪽 안전 자세 기준)
    base_seeds = [
        np.radians([0.0, 75.0, 95.0, 0.0, -55.0, -180.0]),
        np.radians([0.0, 55.0, 110.0, 0.0, -65.0, -180.0]),
        np.radians([0.0, 95.0, 75.0, 0.0, -45.0, -180.0]),
    ]

    for cand in passed_cands[:MAX_IK_CANDIDATES]:
        T_grasp = cand["T_grasp"]
        T_pre = cand["T_pre"]
        tcp_g = cand["tcp_grasp"]
        yaw_est = float(np.arctan2(tcp_g[1], tcp_g[0]))

        # 다양한 시작 시드 (팔꿈치 위쪽 안전 자세 + 그리퍼 회전(roll) 대응 joint_6 변형 포함)
        seeds = []
        # 목표 Housing Y축의 수평 회전각을 이용해 joint_6 초기 추정값 보강 (누운 봉투 회전 대응)
        y_des = T_grasp[:3, 1]
        perp_yaw = np.array([-np.sin(yaw_est), np.cos(yaw_est), 0.0])
        fwd_yaw = np.array([np.cos(yaw_est), np.sin(yaw_est), 0.0])
        roll_est = float(np.arctan2(float(np.dot(y_des[:2], fwd_yaw[:2])), float(np.dot(y_des[:2], perp_yaw[:2]))))
        j6_est = -np.pi + roll_est
        if q_seed_hint is not None:
            s_h = q_seed_hint.copy()
            s_h[0] = yaw_est
            s_h[5] = j6_est
            seeds.append(s_h)
        for bs in base_seeds:
            s_b = bs.copy()
            s_b[0] = yaw_est
            s_b[5] = j6_est
            seeds.append(s_b)

        qg_sol = None
        for s0 in seeds:
            q_try, ok, _ = ik_fn(T_base_arm, T_grasp, s0, iters)
            if ok and abs(float(np.degrees(q_try[4]))) >= 8.0:
                qg_sol = q_try
                break
        if qg_sol is None:
            continue

        # 쌍(Pair) 검증: T_grasp 해 근처에서 연속적인 T_pre 해가 존재하는지 확인
        qp_sol, ok_p, _ = ik_fn(T_base_arm, T_pre, qg_sol, iters)
        if not ok_p or float(np.max(np.abs(np.degrees(qp_sol - qg_sol)[1:5]))) > 75.0:
            continue

        # T_pre -> T_grasp 직선(Cartesian Linear) 경로 IK 해 생성 및 전신(팔 링크 + 공구 OBB) 이격 거리 검증
        min_body_clr = cand["pre_ik_clearance"]
        path_valid = True
        q_cart_path = [qp_sol]
        q_prev = qp_sol
        for s in (0.33, 0.67, 1.0):
            if s < 1.0:
                T_s_goal = T_pre.copy()
                T_s_goal[:3, 3] = T_pre[:3, 3] + (T_grasp[:3, 3] - T_pre[:3, 3]) * s
                q_s, ok_s, _ = ik_fn(T_base_arm, T_s_goal, q_prev, max(25, iters // 2))
                if not ok_s or float(np.max(np.abs(np.degrees(q_s - q_prev)[1:5]))) > 35.0:
                    path_valid = False
                    break
            else:
                q_s = qg_sol
            q_cart_path.append(q_s)
            q_prev = q_s

            Ts_s = fk_fn(T_base_arm, q_s)
            arm_clr = _arm_links_clearance_in_base(Ts_s)
            ok_tool, tool_clr = tool_pose_clearance(
                Ts_s[-1],
                FLOOR_CLEARANCE_PRE_M * (1.0 - s) + FLOOR_CLEARANCE_GRASP_M * s,
                finger_slide_m=cand.get("pre_slide_m", 0.0),
            )
            step_clr = min(arm_clr, tool_clr)
            if not ok_tool or step_clr < MIN_BODY_CLEARANCE_M:
                path_valid = False
                break
            min_body_clr = min(min_body_clr, step_clr)
            if use_env and _env_arm_clearance(Ts_s, T_world_base) < ENV_ARM_CLEARANCE_M:
                rc["env_arm"] = rc.get("env_arm", 0) + 1
                path_valid = False
                break

        if not path_valid:
            continue

        # 보조 경유 포즈: T_hover (T_pre 위쪽 안전 진입점) 및 T_lift (파지 후 수직 상승)
        T_hover = T_pre.copy()
        T_hover[2, 3] += HOVER_EXTRA_Z_M
        qh_sol, ok_h, _ = ik_fn(T_base_arm, T_hover, qp_sol, iters)
        if not ok_h:
            qh_sol = qp_sol.copy()

        T_lift = T_grasp.copy()
        T_lift[2, 3] += LIFT_DELTA_Z_M
        ql_sol, ok_l, _ = ik_fn(T_base_arm, T_lift, qg_sol, iters)
        if not ok_l:
            # 수직 그대로 안 닿으면 몸쪽으로 당기며 안전하게 인양
            T_lift_in = T_lift.copy()
            u_in = T_lift_in[:2, 3] / max(1e-4, float(np.linalg.norm(T_lift_in[:2, 3])))
            T_lift_in[:2, 3] -= u_in * 0.14
            T_lift_in[2, 3] = T_grasp[2, 3] + 0.24
            ql_sol, ok_l, _ = ik_fn(T_base_arm, T_lift_in, qg_sol, iters)
            if not ok_l:
                continue

        # 들어올림 (grasp → lift, 관절 보간) 동안 팔 링크·닫힌 손가락이 벽·장애물에서 떨어져 있는지
        env_clr = cand.get("env_clr", 999.0)
        if use_env:
            lift_bad = False
            for a in (0.25, 0.5, 0.75, 1.0):
                q_a = qg_sol + (ql_sol - qg_sol) * a
                Ts_a = fk_fn(T_base_arm, q_a)
                Pf = _finger_points(Ts_a[-1], cand.get("pre_slide_m", 0.0) + 0.0275)   # 봉투 쥔 손가락 (벌림폭 = 봉투폭 + 5.5 cm 에서 그만큼 닫힘)
                Pf_w = (T_world_base[:3, :3] @ Pf.T).T + T_world_base[:3, 3]
                fc = _env_min_clearance(Pf_w)
                if _env_arm_clearance(Ts_a, T_world_base) < ENV_ARM_CLEARANCE_M or fc < ENV_FINGER_CLEARANCE_M:
                    lift_bad = True
                    break
                env_clr = min(env_clr, fc)
            if lift_bad:
                rc["env_lift"] = rc.get("env_lift", 0) + 1
                continue

        # 다중 기준 스코어링: ① 차체 이격 거리, ② 수직/외곽 접근성, ③ 관절 이동량 및 특이점 여유
        joint_travel = float(np.linalg.norm(qp_sol - q_current))
        wrist_sing_pen = 0.35 if abs(float(np.degrees(qg_sol[4]))) < 18.0 else 0.0
        total_score = (
            2.4 * min(min_body_clr, 0.15)
            + 0.25 * (-cand["ax"][2])
            - 0.18 * joint_travel
            - wrist_sing_pen
            + cand["bonus"]
            + (ENV_SCORE_W * min(env_clr, ENV_SCORE_CAP_M) if use_env else 0.0)   # 벽에서 먼 파지 우선
        )

        if total_score > best_total_score:
            best_total_score = total_score
            best_sol = {
                "q_hover": qh_sol,
                "q_pre": qp_sol,
                "q_grasp": qg_sol,
                "q_cart_path": q_cart_path,
                "q_lift": ql_sol,
                "T_pre_base": T_pre,
                "T_grasp_base": T_grasp,
                "tcp_hover_base": (T_hover[:3, :3] @ TCP_IN_HOUSING) + T_hover[:3, 3],
                "tcp_pre_base": cand["tcp_pre"],
                "tcp_grasp_base": cand["tcp_grasp"],
                "tcp_lift_base": (T_lift[:3, :3] @ TCP_IN_HOUSING) + T_lift[:3, 3],
                "ax_base": cand["ax"],
                "clearance_m": round(float(min_body_clr), 4),
                "env_clearance_m": round(float(env_clr), 4) if use_env else None,
                "pitch_deg": cand["pitch_deg"],
                "yaw_off_deg": cand["yaw_off_deg"],
                "pre_slide_m": round(float(cand.get("pre_slide_m", 0.0)), 4),
                "score": round(float(total_score), 3),
            }

    return best_sol


# ---------------------------------------------------------------------------
# 재배치(REPOSITION_AMR) 정차 위치 탐색 (11-30, jhk)
#  거리만 보는 compute_amr_backoff_pose 는 '봉투는 적정 거리인데 잡는 자세가 나빠 미끄러지는' 경우 답이 없음
#  → 봉투 둘레 후보 정차 위치마다 같은 플래너(후보 생성 → Pre-IK 필터 → 전신 IK)를 미리 돌려 점수가 가장 좋은 곳을 고름
#  출력은 PickTrash.srv 응답 확장안(need_reposition / suggested_base_pose / reposition_reason)과 같은 내용
# ---------------------------------------------------------------------------
BASE_SEARCH_DIST_M = (0.70, 0.765, 0.83)          # 봉투 중심 ~ AMR base_link 중심 수평 거리 후보 (m)
BASE_SEARCH_BEARING_DEG = (0.0, -20.0, 20.0, -40.0, 40.0)   # 봉투 기준 현재 방향에서 돌아간 각 (deg)
BASE_SEARCH_MIN_MOVE_M = 0.05                     # 이보다 덜 움직이는 후보는 '제자리'로 보고 제외 (같은 자세 반복 방지)
BASE_SEARCH_MIN_TURN_DEG = 8.0
BASE_SEARCH_TRAVEL_PEN = 0.30                     # 이동 거리 1 m 당 점수 감점
BASE_SEARCH_FRONTAL_BONUS = 0.004                 # 정면 접근(yaw_off 0°)일수록 가점 (deg 당, 비스듬히 쥐면 미끄러짐)
BASE_SEARCH_VISITED_M = 0.08                      # 이미 서 봤던 자리(위치 8 cm·방향 10° 안)는 다시 고르지 않음
BASE_SEARCH_VISITED_DEG = 10.0
INLINE_SEARCH_ALONG_M = (0.0, -0.08, 0.08, -0.15, 0.15)   # keep_yaw 때 복도 방향 앞뒤 이동 후보 (m)


def search_reposition_base_pose(
    points_in_base_fn: Callable[[np.ndarray], np.ndarray],
    T_world_base: np.ndarray,
    bag_world_xy: np.ndarray,
    T_base_arm: np.ndarray,
    fk_fn: Callable,
    ik_fn: Callable,
    q_current: np.ndarray,
    reason: str,
    keepout_xy: Optional[List[Tuple[np.ndarray, float]]] = None,
    extra_check_fn: Optional[Callable[[np.ndarray], bool]] = None,
    visited_poses: Optional[List[Tuple[float, float, float]]] = None,
    prefer_closer: bool = False,
    keep_yaw: bool = False,
) -> Dict:
    """봉투 둘레 후보 정차 위치에서 파지 가능성을 미리 계산해 가장 좋은 AMR 위치(월드 x, y, yaw) 반환.

    points_in_base_fn(T_world_base_hyp) -> 그 가상 위치 기준 봉투 점군 (base_link 좌표)
    keepout_xy: [(월드 xy, 최소 중심 거리 m)] — Tray AMR 등과 부딪히는 위치 제외
    extra_check_fn(T_world_base_hyp) -> bool — 트레이 투입 자세 도달 등 추가 조건
    visited_poses: [(x, y, yaw_deg)] 이미 서 봤던 자리 → 제외
    prefer_closer: 차체 기울기 초과처럼 '너무 멀리 뻗음'이 원인이면 지금보다 가까운 거리만 먼저 봄 (없으면 전체)
    """
    cur_xy = T_world_base[:2, 3].copy()
    cur_yaw = float(np.arctan2(T_world_base[1, 0], T_world_base[0, 0]))
    v0 = cur_xy - bag_world_xy
    bearing0 = float(np.arctan2(v0[1], v0[0]))
    best, tried = None, []
    cur_d = float(np.linalg.norm(v0))
    dists = [d for d in BASE_SEARCH_DIST_M if d < cur_d - 0.02] if prefer_closer else []
    dists = dists or list(BASE_SEARCH_DIST_M)
    # 후보 정차 위치 목록 (xy, yaw, 기록용 거리, 기록용 각)
    poses = []
    if keep_yaw:
        # 옆 파지 일렬 (11-30): 차 방향은 그대로(복도 방향), 복도를 따라 앞뒤 + 봉투 쪽 거리만 바꿈
        #   → 차체를 돌리지 않아 Tray 가 같은 줄에서 앞뒤로만 따라와 다시 붙음
        #   정면 파지 ②안(11-30): Arm 은 봉투를 보고 있고 복도 방향 = Arm 옆 → '복도 방향' 축을 Arm 옆으로
        #   (봉투가 Arm 앞뒤 쪽(|cos| > 0.7)에 있으면 정면 파지로 봄). 차 방향은 그대로 → Tray 도 회전 없이 다시 붙음
        u = np.array([np.cos(cur_yaw), np.sin(cur_yaw)])
        if abs(float(np.dot(v0, u))) > 0.7 * max(1e-6, float(np.linalg.norm(v0))):
            u = np.array([-u[1], u[0]])
        n_ = v0 - u * float(np.dot(v0, u))
        n_ = n_ / max(1e-6, float(np.linalg.norm(n_)))
        a0 = float(np.dot(v0, u))
        for d in dists:
            for da in INLINE_SEARCH_ALONG_M:
                poses.append((bag_world_xy + n_ * d + u * (a0 + da), cur_yaw, d, da))
    else:
        for d in dists:
            for b_deg in BASE_SEARCH_BEARING_DEG:
                b = bearing0 + np.radians(b_deg)
                xy = bag_world_xy + d * np.array([np.cos(b), np.sin(b)])
                poses.append((xy, float(np.arctan2(bag_world_xy[1] - xy[1], bag_world_xy[0] - xy[0])), d, b_deg))   # 봉투를 정면(+X)으로 봄
    for xy, yaw, d, b_deg in poses:
        if True:
            move = float(np.linalg.norm(xy - cur_xy))
            turn = abs(float(np.degrees((yaw - cur_yaw + np.pi) % (2 * np.pi) - np.pi)))
            rec = {"xy": np.round(xy, 3).tolist(), "yaw_deg": round(float(np.degrees(yaw)), 1), "dist_m": d, "bearing_deg": b_deg}
            if move < BASE_SEARCH_MIN_MOVE_M and turn < BASE_SEARCH_MIN_TURN_DEG:
                rec["skip"] = "same_as_current"; tried.append(rec); continue
            if visited_poses and any(
                float(np.hypot(xy[0] - vx, xy[1] - vy)) < BASE_SEARCH_VISITED_M
                and abs((np.degrees(yaw) - vyaw + 180.0) % 360.0 - 180.0) < BASE_SEARCH_VISITED_DEG
                for vx, vy, vyaw in visited_poses
            ):
                rec["skip"] = "visited"; tried.append(rec); continue
            if keepout_xy and any(float(np.linalg.norm(xy - np.asarray(k[0])[:2])) < k[1] for k in keepout_xy):
                rec["skip"] = "keepout"; tried.append(rec); continue
            T_hyp = T_world_base.copy()
            c, s = np.cos(yaw), np.sin(yaw)
            T_hyp[:3, :3] = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
            T_hyp[:2, 3] = xy
            if extra_check_fn is not None and not extra_check_fn(T_hyp):
                rec["skip"] = "drop_unreachable"; tried.append(rec); continue
            pts = points_in_base_fn(T_hyp)
            if len(pts) < 8:
                rec["skip"] = "no_points"; tried.append(rec); continue
            cands, info = generate_grasp_candidates(pts)
            passed, _ = pre_ik_safety_filter(cands, T_hyp)
            sol = select_best_grasp_with_ik(passed, T_base_arm, fk_fn, ik_fn, q_current, iters=55, T_world_base=T_hyp) if passed else None
            if sol is None:
                rec["skip"] = "no_grasp"; tried.append(rec); continue
            score = sol["score"] - BASE_SEARCH_TRAVEL_PEN * move - BASE_SEARCH_FRONTAL_BONUS * abs(sol["yaw_off_deg"])
            rec.update(score=round(float(score), 3), pitch_deg=sol["pitch_deg"], yaw_off_deg=sol["yaw_off_deg"],
                       morphology=info["morphology"], move_m=round(move, 3))
            tried.append(rec)
            if best is None or score > best["score"]:
                best = rec
    if best is None:
        return {"need_reposition": False, "reposition_reason": reason, "message": "no_reachable_base_pose", "tried": tried}
    return {
        "need_reposition": True,
        "reposition_reason": reason,
        "suggested_base_pose": {"frame": "world", "x": best["xy"][0], "y": best["xy"][1], "yaw_deg": best["yaw_deg"]},
        "expected": {k: best[k] for k in ("score", "pitch_deg", "yaw_off_deg", "morphology", "move_m", "dist_m", "bearing_deg")},
        "tried": tried,
    }


def compute_amr_backoff_pose(
    pts_base: np.ndarray,
    T_world_base: np.ndarray,
    optimal_dist_m: float = OPTIMAL_AMR_DIST_M,
) -> Dict:
    """유효 파지 후보가 0개일 때 최적 파지 거리(차체 외곽 ~41cm)로 재배치하는 REPOSITION_AMR 포즈 반환."""
    c_base = np.mean(pts_base, axis=0)
    dist_xy = float(np.linalg.norm(c_base[:2]))
    reason = "too_close_back_off" if dist_xy < 0.62 else ("too_far_move_forward" if dist_xy > 0.85 else "obstructed_reposition")

    # 타겟에서 현재 AMR 방향 단위벡터로 optimal_dist_m 만큼 물러선 위치를 새 AMR 목표로 지정
    dir_from_bag = -c_base[:2]
    dn = float(np.linalg.norm(dir_from_bag))
    u_back = dir_from_bag / dn if dn > 1e-4 else np.array([-1.0, 0.0])

    new_base_in_cur = np.array([c_base[0] + u_back[0] * optimal_dist_m,
                                c_base[1] + u_back[1] * optimal_dist_m,
                                0.0, 1.0])
    new_base_world = (T_world_base @ new_base_in_cur)[:3]

    # 새 위치에서 봉투를 정면(+X)으로 바라보는 월드 yaw 계산
    bag_world = (T_world_base @ np.append(c_base, 1.0))[:3]
    look_vec = bag_world[:2] - new_base_world[:2]
    new_yaw_rad = float(np.arctan2(look_vec[1], look_vec[0]))

    return {
        "action": "REPOSITION_AMR",
        "reason": reason,
        "current_dist_m": round(dist_xy, 3),
        "target_base_world_xy": np.round(new_base_world[:2], 3).tolist(),
        "target_base_world_yaw_deg": round(float(np.degrees(new_yaw_rad)), 1),
    }
