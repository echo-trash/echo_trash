"""
쓰레기 봉투 물리 튜닝 프리셋 정의 (Tier 1 강체 / Tier 2 2분할 처짐 / Tier 3 FEM 연체)

사용 방법:
  1. 아래 PRESETS 딕셔너리에서 원하는 프리셋의 숫자를 직접 수정합니다.
  2. run_physics_lab.py 상단의 PRESET 이름을 고른 뒤 VS Code 'Run Remotely'로 실행합니다.
  3. Isaac Sim에서 Play를 누르면 집기 -> 인양 -> 미니 바구니 하차 -> 안착까지 자동 측정됩니다.

================================================================================
[파라미터 튜닝 가이드 — 어떤 값을 바꾸면 어떻게 변하나요?]
================================================================================
■ 공통 (Tier 1 / 2 / 3)
  - mass_kg        : 봉투 질량(kg). 5L≈1.5, 10L≈3.0, 20L≈5.0 (무거울수록 미끄러짐 테스트 강도 ↑)
  - size_m         : (폭, 깊이, 높이) 미터. 20L=(0.27, 0.27, 0.45), 10L=(0.21, 0.21, 0.35)
  - pose_mode      : 초기 자세 ("standing" | "lying_x" | "lying_y" | "tilted_25")
  - spawn_offset_xy: Arm AMR 기준 스폰 위치 (전방 m, 좌측 m). 기본 (0.765, 0.0)

■ Tier 1 (강체 + Compliant Contact — 60 FPS 안정, 가장 빠른 튜닝)
  - com_z_ratio         : 무게중심 높이 비율 (0.25~0.50). 낮을수록(0.28~0.34) 오뚝이처럼 바닥이 묵직하게 착지
  - linear_damping      : 직선 흔들림 억제 (0.1~2.0). 올리면 떨어질 때 공기저항처럼 둔탁해짐
  - angular_damping     : 회전/구름 억제 (0.5~5.0). 올리면 바구니 안에서 데굴데굴 구르지 않고 멈춤
  - static_friction     : 정지 마찰 (0.4~2.0). 낮추면(0.5) 그리퍼에서 미끄러짐, 높이면(1.4~1.8) 꽉 잡힘
  - dynamic_friction    : 운동 마찰 (0.3~1.8). 보통 static_friction의 75~85%
  - restitution         : 반발 계수 (0.0~0.5). 비닐봉투는 0.0 고정 권장 (0.1만 되어도 통통 튐)
  - compliant_stiffness : 접촉 탄성 (0=단단한 돌, 1500=매우 말랑, 4000=비닐 적당, 10000=단단한 비닐)
  - compliant_damping   : 접촉 충격 흡수 (200~1500). 높을수록 바구니에 떨어질 때 튕김이 사라짐
  - collider_approx     : "convexHull"(빠름) | "convexDecomposition"(윤곽 정밀) | "sdf"(가장 정밀, 약간 무거움)

■ Tier 2 (상단 매듭 Neck + 하단 몸통 Body 2분할 탄성 처짐)
  - Tier 1 파라미터 + 아래 관절(D6) 파라미터로 '매듭을 들었을 때 몸통이 처지는 정도' 조절
  - neck_mass_ratio     : 전체 질량 중 상단 매듭 비율 (0.12~0.25). 낮을수록 몸통이 묵직하게 처짐
  - joint_rot_limit_deg : 매듭-몸통 꺾임 최대 각도 (12~30 deg)
  - joint_stiffness     : 탄성 복원력 (5.0=흐물흐물, 12.0=적당, 30.0=빳빳함)
  - joint_damping       : 처짐 흔들림 감쇠 (1.5~6.0). 높을수록 출렁거림이 빨리 멈춤

■ Tier 3 (FEM 볼륨 연체 — GPU PhysX 자동 활성화, 실시간 구겨짐)
  - youngs_modulus      : 재질 강성 Pa (1.5e4=매우 말랑, 2.8e4=적당, 8.0e4=단단한 봉투)
  - poissons_ratio      : 압축 시 옆으로 퍼지는 비율 (0.25~0.40). 0.32 전후가 공기층 압축 느낌
  - elasticity_damping  : 내부 탄성 감쇠 (0.05~0.30). 올리면 젤리처럼 출렁거리는 현상 제거
  - damping_scale       : 전체 속도 감쇠 (0.5~1.0)
  - density             : 밀도 kg/m³ (60~220). 부피에 곱해져 전체 무게 결정
  - dynamic_friction    : 연체 표면 마찰 (0.8~1.8)
  - sim_hex_res         : FEM 격자 해상도 (8=빠름/거침, 10=적당, 14=정밀/무거움)
  - solver_iters        : 솔버 반복 횟수 (16~32). 높을수록 그리퍼 관통(뚫림) 감소
================================================================================
"""

from typing import Dict, Any

PRESETS: Dict[str, Dict[str, Any]] = {
    # ------------------------------------------------------------------
    # [Tier 1] 강체 기반 튜닝 프리셋 (CPU PhysX 60Hz)
    # ------------------------------------------------------------------
    "tier1_baseline": {
        "description": "기존 demo_bag_pick 기본 강체 (비교 기준선)",
        "tier": 1,
        "mass_kg": 5.0,
        "size_m": (0.27, 0.27, 0.45),
        "pose_mode": "standing",
        "spawn_offset_xy": (0.765, 0.0),
        "com_z_ratio": None,            # None = 기본 기하 중심
        "linear_damping": 0.05,
        "angular_damping": 0.05,
        "max_depenetration_vel": 2.0,
        "static_friction": 1.0,
        "dynamic_friction": 0.8,
        "restitution": 0.0,
        "compliant_stiffness": 0.0,     # 0 = 일반 강체 접촉
        "compliant_damping": 0.0,
        "collider_approx": "convexHull",
    },
    "tier1_compliant_soft": {
        "description": "Tier 1 권장안: 저중심 + 고감쇠 + Compliant 비닐 접촉 (20L 5kg)",
        "tier": 1,
        "mass_kg": 5.0,
        "size_m": (0.27, 0.27, 0.45),
        "pose_mode": "standing",
        "spawn_offset_xy": (0.765, 0.0),
        "com_z_ratio": 0.30,            # 바닥에서 30% 높이 저중심
        "linear_damping": 0.8,
        "angular_damping": 3.5,
        "max_depenetration_vel": 0.75,
        "static_friction": 1.6,
        "dynamic_friction": 1.3,
        "restitution": 0.0,
        "compliant_stiffness": 4000.0,  # 살짝 눌리는 비닐 감촉
        "compliant_damping": 650.0,     # 바구니 낙하 충격 흡수
        "collider_approx": "convexDecomposition",
    },
    "tier1_compliant_10l": {
        "description": "Tier 1 10L(3kg) 저중심 + Compliant 비닐 접촉",
        "tier": 1,
        "mass_kg": 3.0,
        "size_m": (0.21, 0.21, 0.35),
        "pose_mode": "standing",
        "spawn_offset_xy": (0.765, 0.0),
        "com_z_ratio": 0.32,
        "linear_damping": 0.8,
        "angular_damping": 3.2,
        "max_depenetration_vel": 0.75,
        "static_friction": 1.5,
        "dynamic_friction": 1.2,
        "restitution": 0.0,
        "compliant_stiffness": 3500.0,
        "compliant_damping": 600.0,
        "collider_approx": "convexDecomposition",
    },
    "tier1_small_round": {
        "description": "Tier 1 소형 짤막·둥근 검정 비닐봉지 (5~10L, 2.0kg)",
        "tier": 1,
        "mass_kg": 2.0,
        "size_m": (0.22, 0.22, 0.25),
        "pose_mode": "standing",
        "spawn_offset_xy": (0.765, 0.0),
        "com_z_ratio": 0.34,
        "linear_damping": 0.7,
        "angular_damping": 3.0,
        "max_depenetration_vel": 0.75,
        "static_friction": 1.5,
        "dynamic_friction": 1.2,
        "restitution": 0.0,
        "compliant_stiffness": 3200.0,
        "compliant_damping": 600.0,
        "collider_approx": "convexDecomposition",
    },
    "tier1_slippery_stress": {
        "description": "Tier 1 미끄러운 비닐 스트레스 테스트 (마찰 0.55/0.45, 5kg)",
        "tier": 1,
        "mass_kg": 5.0,
        "size_m": (0.27, 0.27, 0.45),
        "pose_mode": "standing",
        "spawn_offset_xy": (0.765, 0.0),
        "com_z_ratio": 0.32,
        "linear_damping": 0.5,
        "angular_damping": 2.0,
        "max_depenetration_vel": 0.75,
        "static_friction": 0.55,
        "dynamic_friction": 0.45,
        "restitution": 0.0,
        "compliant_stiffness": 4000.0,
        "compliant_damping": 650.0,
        "collider_approx": "convexDecomposition",
    },

    # ------------------------------------------------------------------
    # [Tier 2] 상단 매듭(Neck) + 하단 몸통(Body) 2분할 탄성 처짐 (CPU PhysX 60Hz)
    # ------------------------------------------------------------------
    "tier2_dualsag": {
        "description": "Tier 2: 상단 매듭 + 하단 몸통 2분할 탄성 처짐 모델 (3.0kg 기준)",
        "tier": 2,
        "mass_kg": 3.0,
        "size_m": (0.27, 0.27, 0.32),   # 균일 스케일 시 폭 ~0.29m로 2FGP20 최대 개방폭(0.35m) 내 여유 확보
        "pose_mode": "standing",
        "spawn_offset_xy": (0.765, 0.0),
        "neck_mass_ratio": 0.16,
        "linear_damping": 0.8,
        "angular_damping": 3.2,
        "max_depenetration_vel": 0.75,
        "static_friction": 1.6,
        "dynamic_friction": 1.3,
        "restitution": 0.0,
        "compliant_stiffness": 4000.0,
        "compliant_damping": 650.0,
        "joint_rot_limit_deg": 22.0,
        "joint_stiffness": 14.0,
        "joint_damping": 3.5,
    },

    # ------------------------------------------------------------------
    # [Tier 3] FEM 볼륨 연체 실시간 구겨짐 (GPU PhysX 자동 활성화)
    # ------------------------------------------------------------------
    "tier3_deformable": {
        "description": "Tier 3: FEM 볼륨 연체 실시간 구겨짐 (GPU PhysX 자동 활성화, 자가충돌 꺼서 뭉개짐 폭발 방지)",
        "tier": 3,
        "mass_kg": 2.5,                 # 참고용(실제 질량은 density * volume으로 결정)
        "size_m": (0.26, 0.26, 0.36),
        "pose_mode": "standing",
        "spawn_offset_xy": (0.765, 0.0),
        "youngs_modulus": 1.6e5,        # Pa: 8e4(말랑) ~ 1.6e5(적당) ~ 3e5(단단). 너무 낮으면 그리퍼에 뭉개짐
        "poissons_ratio": 0.32,
        "elasticity_damping": 0.26,     # 내부 감쇠: 높을수록 젤리 출렁임 억제
        "damping_scale": 0.90,
        "density": 140.0,               # kg/m^3
        "dynamic_friction": 1.6,
        "sim_hex_res": 10,
        "solver_iters": 28,
        "vertex_velocity_damping": 0.012,
        "self_collision": False,        # True면 그리퍼로 꽉 집을 때 내부 메쉬 자가충돌 폭발 발생 -> False 권장
        "contact_offset": 0.003,
        "max_pinch_slide_m": 0.068,     # Tier 3 과압착 방지용 최대 슬라이드 닫힘 한계 (0.055~0.080 조절)
    },
    "tier3_half_full_tuned": {
        "description": "Tier 3 사용자 튜닝 저장값: 속이 덜 찬 쓰레기봉투 (Youngs 2.4e5, ContactOffset 3mm)",
        "tier": 3,
        "mass_kg": 2.5,
        "size_m": (0.26, 0.26, 0.36),
        "pose_mode": "standing",
        "spawn_offset_xy": (0.765, 0.0),
        "youngs_modulus": 2.4e5,
        "poissons_ratio": 0.30,
        "elasticity_damping": 0.15,
        "damping_scale": 0.90,
        "density": 140.0,
        "dynamic_friction": 1.6,
        "sim_hex_res": 10,
        "solver_iters": 28,
        "vertex_velocity_damping": 0.012,
        "self_collision": False,
        "contact_offset": 0.003,
        "max_pinch_slide_m": 0.105,
    },
}


def get_preset(name: str, pose_override: str = None) -> Dict[str, Any]:
    if name not in PRESETS:
        raise KeyError(f"알 수 없는 프리셋 '{name}'. 사용 가능: {list(PRESETS.keys())}")
    cfg = dict(PRESETS[name])
    cfg["name"] = name
    if pose_override:
        cfg["pose_mode"] = pose_override
    return cfg
