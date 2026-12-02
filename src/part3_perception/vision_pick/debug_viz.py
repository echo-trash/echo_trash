"""Isaac Sim 뷰포트 3D 디버그 시각화 마커 (카메라/YOLO 무간섭 보장).

핵심 원칙:
- `hide_debug_markers()`를 D455 캡처 직전에 호출해 마커가 RGB/Depth 및 YOLO에 절대 찍히지 않게 보장한다.
- 추정/계획 완료 후 `show_grasp_debug_markers()`를 호출해 뷰포트에 아래 요소를 렌더링한다:
  1. 추정 TCP 중심 구체 (노랑)
  2. 6-DoF 좌표축 (빨강: +X 하향 접근축, 초록: +Y 조 닫힘축, 파랑: +Z 법선축)
  3. 2FGP20 열린 양쪽 핑거 패드 위치 바 (시안, 폭 0.33m)
  4. PRE_GRASP 대기 위치 링/구체 (보라, +pre_grasp_offset_z_m)
"""

from __future__ import annotations

from typing import Optional
import numpy as np

DEBUG_ROOT = "/World/VisionPickDebug"


def hide_debug_markers(root_path: str = DEBUG_ROOT) -> None:
    """D455 RGB-D 캡처 직전에 호출: 디버그 마커(/World/VisionPickDebug, /World/IK_Targets)를 숨겨 YOLO/Depth 간섭을 0%로 차단."""
    import omni.usd
    from pxr import UsdGeom

    st = omni.usd.get_context().get_stage()
    for p in (root_path, "/World/IK_Targets"):
        prim = st.GetPrimAtPath(p)
        if prim.IsValid():
            UsdGeom.Imageable(prim).MakeInvisible()


def show_grasp_debug_markers(
    pos_world_m: np.ndarray,
    R_world_housing: np.ndarray,
    pre_grasp_offset_z_m: float = 0.14,
    gripper_open_m: float = 0.33,
    root_path: str = DEBUG_ROOT,
    pos_pre_world_m: Optional[np.ndarray] = None,
    tiny: bool = True,
) -> None:
    """추정 완료 후 뷰포트에 6-DoF TCP + PRE_GRASP + 하강 경로 마커 렌더링.

    - tiny=True (기본): 점군 도트 수준의 초소형 마커(반경 2.5~5mm, 축 5cm/1.5mm)로 뷰포트 가림 최소화.
    - pos_pre_world_m 지정 시 실제 경사 접근(PRE_GRASP -> GRASP) 경로대로 점선 배치.
    """
    import omni.usd
    from pxr import Gf, UsdGeom

    st = omni.usd.get_context().get_stage()
    if st.GetPrimAtPath(root_path):
        st.RemovePrim(root_path)
    root_prim = st.DefinePrim(root_path, "Xform")
    UsdGeom.Imageable(root_prim).MakeVisible()

    p = np.asarray(pos_world_m, dtype=float).reshape(3)
    R = np.asarray(R_world_housing, dtype=float).reshape(3, 3)
    p_pre = (
        np.asarray(pos_pre_world_m, dtype=float).reshape(3)
        if pos_pre_world_m is not None
        else p + np.array([0.0, 0.0, float(pre_grasp_offset_z_m)], dtype=float)
    )

    r_tcp = 0.005 if tiny else 0.020
    r_pre = 0.004 if tiny else 0.015
    r_wp = 0.0025 if tiny else 0.007
    ax_len = 0.055 if tiny else 0.14
    ax_rad = 0.0015 if tiny else 0.005

    # 1) 추정 TCP 중심 점 (노랑)
    sp = UsdGeom.Sphere.Define(st, f"{root_path}/tcp_center")
    sp.CreateRadiusAttr(r_tcp)
    sp.CreateDisplayColorAttr([Gf.Vec3f(1.0, 0.90, 0.0)])
    UsdGeom.XformCommonAPI(sp.GetPrim()).SetTranslate(Gf.Vec3d(*p.tolist()))

    # 2) PRE_GRASP 진입점 (마젠타)
    sp_pre = UsdGeom.Sphere.Define(st, f"{root_path}/pre_grasp_center")
    sp_pre.CreateRadiusAttr(r_pre)
    sp_pre.CreateDisplayColorAttr([Gf.Vec3f(0.85, 0.20, 0.95)])
    UsdGeom.XformCommonAPI(sp_pre.GetPrim()).SetTranslate(Gf.Vec3d(*p_pre.tolist()))

    # 3) 6-DoF 좌표축 (X=빨강 접근, Y=초록 조 닫힘, Z=파랑 법선)
    def _add_cyl(name: str, p_start: np.ndarray, dvec: np.ndarray, length: float, radius: float, rgb) -> None:
        c = UsdGeom.Cylinder.Define(st, f"{root_path}/{name}")
        c.CreateRadiusAttr(radius)
        c.CreateHeightAttr(length)
        c.CreateDisplayColorAttr([Gf.Vec3f(*rgb)])
        d = dvec / max(float(np.linalg.norm(dvec)), 1e-9)
        mid = p_start + d * (length * 0.5)
        q = Gf.Rotation(Gf.Vec3d(0.0, 0.0, 1.0), Gf.Vec3d(*d.tolist())).GetQuat()
        xf = UsdGeom.Xformable(c.GetPrim())
        xf.ClearXformOpOrder()
        xf.AddTranslateOp().Set(Gf.Vec3d(*mid.tolist()))
        xf.AddOrientOp().Set(Gf.Quatf(float(q.GetReal()), *[float(v) for v in q.GetImaginary()]))

    _add_cyl("axis_x_approach", p, R[:, 0], ax_len, ax_rad, (1.0, 0.15, 0.15))
    _add_cyl("axis_y_jaw_close", p, R[:, 1], ax_len, ax_rad, (0.15, 1.0, 0.25))
    _add_cyl("axis_z_normal", p, R[:, 2], ax_len * 0.8, ax_rad, (0.15, 0.45, 1.0))

    # 4) 2FGP20 열린 양쪽 손가락 패드 위치 (tiny 모드에서는 생략해 화면 깔끔하게 유지)
    if not tiny:
        y_dir = R[:, 1]
        z_dir = R[:, 2]
        half_w = float(gripper_open_m) * 0.5
        for idx, sgn in enumerate((-1.0, 1.0)):
            pad_c = p + sgn * y_dir * half_w
            _add_cyl(f"jaw_pad_{idx}", pad_c - z_dir * 0.045, z_dir, 0.09, 0.007, (0.0, 0.90, 1.0))

    # 5) PRE_GRASP -> DESCEND 하강 경로 점선 (라임)
    for k in range(1, 6):
        alpha = float(k) / 6.0
        pw = p + (p_pre - p) * alpha
        wp = UsdGeom.Sphere.Define(st, f"{root_path}/desc_wp_{k}")
        wp.CreateRadiusAttr(r_wp)
        wp.CreateDisplayColorAttr([Gf.Vec3f(0.4, 1.0, 0.4)])
        UsdGeom.XformCommonAPI(wp.GetPrim()).SetTranslate(Gf.Vec3d(*pw.tolist()))
