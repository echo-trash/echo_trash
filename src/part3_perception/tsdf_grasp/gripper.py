"""평행 그리퍼 기하 모델 (기본값: OnRobot 2FGP20, Isaac `m0609_2fgp20` 실측치).

좌표계 = 그리퍼 TCP 프레임
  x: 접근 방향 (손가락 끝이 향하는 쪽, 양수 = 물체 쪽)
  y: 닫힘 축 (두 손가락이 마주 보며 움직이는 축)
  z: x × y
단위는 모두 m.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class ParallelGripper:
    # 벌림/닫힘 한계: 시뮬 2FGP20 은 손가락당 슬라이드 0~0.085 m → 내측 간격 0.35 ~ 0.18 m
    max_open_m: float = 0.330          # 안전하게 쓸 최대 벌림 (실측 0.350 - 여유 2 cm)
    min_close_m: float = 0.180         # 힘 제어로 닫을 수 있는 최소 간격 (0.35 - 2 x 0.085)
    open_margin_m: float = 0.040       # 벌림 = 물체 폭 + 이 여유 (양쪽 2 cm)
    squeeze_margin_m: float = 0.020    # 물체 폭이 최소 간격보다 이만큼은 넓어야 '꽉' 쥘 수 있음
    # 손가락 (TCP 기준): 접근축으로 TCP 뒤 0.165 m ~ 앞 0.060 m, 두께 0.06 m, 너비(z) ±0.075 m
    finger_back_m: float = 0.165
    finger_ahead_m: float = 0.060
    finger_thick_m: float = 0.060
    finger_half_width_m: float = 0.075
    # 하우징 박스 (TCP 기준)
    housing_min: np.ndarray = field(default_factory=lambda: np.array([-0.315, -0.205, -0.095]))
    housing_max: np.ndarray = field(default_factory=lambda: np.array([-0.155, +0.205, +0.145]))

    def width_ok(self, width_m: float) -> bool:
        """이 폭의 물체를 벌려서 넣고, 닫아서 꽉 쥘 수 있는가."""
        return (self.min_close_m + self.squeeze_margin_m) <= width_m <= (self.max_open_m - self.open_margin_m)

    def opening_for(self, width_m: float) -> float:
        return float(min(self.max_open_m, width_m + self.open_margin_m))

    def finger_boxes(self, opening_m: float):
        """열린 상태의 두 손가락 박스 [(lo, hi), (lo, hi)] (TCP 프레임)."""
        half = opening_m / 2.0
        lo_x, hi_x = -self.finger_back_m, self.finger_ahead_m
        w = self.finger_half_width_m
        return [
            (np.array([lo_x, half, -w]), np.array([hi_x, half + self.finger_thick_m, w])),
            (np.array([lo_x, -half - self.finger_thick_m, -w]), np.array([hi_x, -half, w])),
        ]


def box_grid(lo: np.ndarray, hi: np.ndarray, step: float = 0.015) -> np.ndarray:
    """박스 내부를 균일 격자 점으로 샘플링 (충돌/안 보임 검사용)."""
    axes = [np.arange(lo[i], hi[i] + 1e-9, step) if hi[i] - lo[i] > step else np.array([(lo[i] + hi[i]) / 2]) for i in range(3)]
    return np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
