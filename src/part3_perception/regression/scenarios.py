"""부분 점군 회귀 테스트 시나리오 정의 (에셋 × 자세 × 카메라 시점).

- 캡처(Isaac Sim 원격)와 합성 샘플 생성(오프라인)이 같은 정의를 공유합니다.
- 좌표계: 캡처 씬에서는 world == base_link (z=0 지면). 로봇은 -X 쪽에서 +X 방향으로 접근한다고 가정합니다.
- 카메라 시점은 봉투 bbox 중심 기준 (거리, 내림각, 방위각)으로 정의합니다.
  방위각 0° = 봉투의 -X 쪽(로봇 접근 방향)에서 바라봄.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, List, Tuple

import numpy as np


@dataclass(frozen=True)
class AssetSpec:
    name: str
    usd_rel_path: str                   # 저장소 루트 기준 경로 (원격 PC에서도 같은 상대 경로)
    scale: float = 1.0
    # None 이면 에셋의 upAxis 를 읽어 Y-up 일 때 X+90° 로 자동으로 세움
    upright_rot_deg: Tuple[float, float, float] | None = None
    # 합성(오프라인) 모드용 타원체 반지름 (서 있는 자세 기준, m)
    synth_radii: Tuple[float, float, float] = (0.11, 0.10, 0.17)


@dataclass(frozen=True)
class PoseSpec:
    name: str
    rot_deg: Tuple[float, float, float]  # 세운 뒤 추가로 적용하는 XYZ 오일러 회전 (deg)
    expected_morph: str = ""             # 참고용 (판정은 GT 플래너 결과를 기준으로 함)


@dataclass(frozen=True)
class ViewSpec:
    name: str
    range_m: float     # 카메라 ~ 봉투 bbox 중심 3D 거리
    elev_deg: float    # 내림각 (0 = 수평, 90 = 수직 하향)
    azim_deg: float = 0.0


@dataclass
class Suite:
    name: str
    assets: List[AssetSpec]
    poses: List[PoseSpec]
    views: List[ViewSpec]
    bag_xy: Tuple[float, float] = (0.75, 0.0)
    # 다중 시점 융합 조합 (평가 단계에서 사용)
    fusions: List[Tuple[str, ...]] = field(default_factory=list)
    image_wh: Tuple[int, int] = (640, 480)

    def to_dict(self) -> Dict:
        return asdict(self)

    def sample_names(self) -> List[str]:
        return [sample_name(a.name, p.name, v.name) for a in self.assets for p in self.poses for v in self.views]


def sample_name(asset: str, pose: str, view: str) -> str:
    return f"{asset}__{pose}__{view}"


def parse_sample_name(name: str) -> Tuple[str, str, str]:
    asset, pose, view = name.split("__")
    return asset, pose, view


def view_eye_position(center: np.ndarray, view: ViewSpec) -> np.ndarray:
    """봉투 중심과 시점 정의로 카메라 위치(base_link)를 계산."""
    el = np.deg2rad(view.elev_deg)
    az = np.deg2rad(view.azim_deg)
    horiz = view.range_m * np.cos(el)
    # 방위각 0° = -X 쪽에서 바라봄
    return np.array(
        [
            center[0] - horiz * np.cos(az),
            center[1] - horiz * np.sin(az),
            center[2] + view.range_m * np.sin(el),
        ],
        dtype=np.float64,
    )


def lookat_T_base_cam_optical(eye: np.ndarray, target: np.ndarray) -> np.ndarray:
    """camera_optical_frame(x 오른쪽, y 아래, z 전방) → base_link 4x4 변환."""
    fwd = np.asarray(target, float) - np.asarray(eye, float)
    fwd /= np.linalg.norm(fwd)
    up = np.array([0.0, 0.0, 1.0])
    if abs(float(fwd @ up)) > 0.98:
        up = np.array([1.0, 0.0, 0.0])
    right = np.cross(fwd, up)
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = right, down, fwd, eye
    return T


# ---------------------------------------------------------------------------
# 기본 스위트
# ---------------------------------------------------------------------------
DEFAULT_ASSETS = [
    # Y-up 에셋 (높이 0.79 m) → 자동 세움 + 0.45 스케일 (~0.36 m), 기존 capture_isaac_samples.py 와 동일
    AssetSpec("tied", "assets/props/full_trash_bag_tied/full-trash-bag-tied.usd", 0.45, None, (0.12, 0.11, 0.18)),
    # 팀 공용 Tier1 강체 봉투 (0.235 × 0.206 × 0.256 m)
    AssetSpec("tier1", "assets/props/trashbag_2k.gltf/trashbag_tier1_sdf.usd", 1.0, None, (0.117, 0.103, 0.128)),
]

DEFAULT_POSES = [
    PoseSpec("standing", (0.0, 0.0, 0.0), "standing_pouch"),
    PoseSpec("leaning25", (25.0, 0.0, 0.0), "standing_pouch"),
    PoseSpec("lying_cross", (90.0, 0.0, 0.0), "lying_elongated"),     # 긴 축이 시선에 수직(Y)
    PoseSpec("lying_toward", (0.0, 90.0, 0.0), "lying_elongated"),    # 긴 축이 시선 방향(X)
    PoseSpec("lying_oblique", (90.0, 0.0, 35.0), "lying_elongated"),
]

DEFAULT_VIEWS = [
    ViewSpec("far15", 1.45, 15.0),   # Pre-Stop 원거리 수평
    ViewSpec("mid45", 0.85, 45.0),
    ViewSpec("close60", 0.60, 60.0),
    ViewSpec("top85", 0.75, 85.0),
]

DEFAULT_FUSIONS = [
    ("far15", "mid45"),
    ("far15", "close60"),
    ("far15", "top85"),
    ("far15", "mid45", "close60"),
]


def default_suite(name: str = "default") -> Suite:
    return Suite(
        name=name,
        assets=list(DEFAULT_ASSETS),
        poses=list(DEFAULT_POSES),
        views=list(DEFAULT_VIEWS),
        fusions=list(DEFAULT_FUSIONS),
    )


def quick_suite(name: str = "quick") -> Suite:
    """원격 연결 확인용 소형 스위트 (에셋 1 × 자세 2 × 시점 2)."""
    return Suite(
        name=name,
        assets=[DEFAULT_ASSETS[0]],
        poses=[DEFAULT_POSES[0], DEFAULT_POSES[2]],
        views=[DEFAULT_VIEWS[0], DEFAULT_VIEWS[1]],
        fusions=[("far15", "mid45")],
    )


SUITES = {"default": default_suite, "quick": quick_suite}
