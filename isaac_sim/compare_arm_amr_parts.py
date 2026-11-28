"""Echo Trash — 월드를 비우고 [AMR+상판] / [합체 Arm AMR] / [로봇팔 단독] 3종을 나란히 비교하는 씬 로더.

Isaac Sim Script Editor 또는 VS Code Isaac Sim 익스텐션에서 실행하면:
1. 현재 월드를 비우고(`new_stage`) 평면 바닥 + 조명만 생성
2. X축을 따라 3가지 모델을 1.25 m 간격으로 나란히 배치
   - x = -1.25 m : AMR + 상판만 (`01_AMR_With_Stand`)
   - x =  0.00 m : 합체 모델 (`02_Combined_Arm_AMR`, mobile_manipulator_m0609c.usd)
   - x = +1.25 m : 로봇팔 단독 원본 (`03_Arm_Only_M0609C`, M0609 + 2FGP20 곡면)
3. 콜라이더 와이어프레임 표시 및 3종 전체 조망 카메라 설정
"""

import os
from pathlib import Path

import carb
import omni.timeline
import omni.usd
from isaacsim.core.utils.viewports import set_camera_view
from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade, Vt


def _repo_root() -> Path:
    if os.environ.get("ECHO_TRASH_ROOT"):
        return Path(os.environ["ECHO_TRASH_ROOT"]).resolve()
    candidates = []
    f = globals().get("__file__")
    if f:
        p = Path(f).resolve()
        candidates.extend([p] + list(p.parents))
    candidates.extend([Path.cwd()] + list(Path.cwd().parents))
    candidates.extend([Path.home() / "workspace" / "echo_trash", Path.home() / "echo_trash"])
    for cand in candidates:
        if (cand / "AGENTS.md").is_file() and (cand / "assets" / "robot").is_dir():
            return cand
    raise RuntimeError("ECHO_TRASH_ROOT 환경변수를 저장소 루트로 지정하세요.")


def build_comparison_stage(enable_collider_viz: bool = True) -> None:
    root = _repo_root()
    mm_usd = root / "assets" / "robot" / "mobile_manipulator" / "mobile_manipulator_m0609c.usd"
    arm_world_usd = root / "isaac_sim" / "m0609_force_grasp_world.usda"

    tl = omni.timeline.get_timeline_interface()
    tl.stop()
    carb.settings.get_settings().set("/app/omni.graph.scriptnode/opt_in", True)

    ctx = omni.usd.get_context()
    ctx.new_stage()
    stage = ctx.get_stage()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())

    # 물리 씬 & 조명 & 바닥
    ps = UsdPhysics.Scene.Define(stage, "/World/physicsScene")
    ps.CreateGravityDirectionAttr(Gf.Vec3f(0.0, 0.0, -1.0))
    ps.CreateGravityMagnitudeAttr(9.81)
    psx = PhysxSchema.PhysxSceneAPI.Apply(ps.GetPrim())
    psx.CreateSolverTypeAttr("TGS")
    psx.CreateTimeStepsPerSecondAttr(120)

    UsdLux.DomeLight.Define(stage, "/World/DomeLight").CreateIntensityAttr(900.0)
    sun = UsdLux.DistantLight.Define(stage, "/World/DistantLight")
    sun.CreateIntensityAttr(1800.0)
    UsdGeom.Xformable(sun).AddRotateXYZOp().Set(Gf.Vec3f(45.0, 20.0, 0.0))

    gp = UsdGeom.Mesh.Define(stage, "/World/GroundPlane")
    gp.CreatePointsAttr(Vt.Vec3fArray([
        Gf.Vec3f(-6.0, -4.0, 0.0), Gf.Vec3f(6.0, -4.0, 0.0),
        Gf.Vec3f(6.0, 4.0, 0.0), Gf.Vec3f(-6.0, 4.0, 0.0),
    ]))
    gp.CreateFaceVertexCountsAttr(Vt.IntArray([4]))
    gp.CreateFaceVertexIndicesAttr(Vt.IntArray([0, 1, 2, 3]))
    gp.CreateNormalsAttr(Vt.Vec3fArray([Gf.Vec3f(0.0, 0.0, 1.0)] * 4))
    gp.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    UsdPhysics.CollisionAPI.Apply(gp.GetPrim())

    gp_mat = UsdShade.Material.Define(stage, "/World/GroundMat")
    gp_sh = UsdShade.Shader.Define(stage, "/World/GroundMat/Shader")
    gp_sh.CreateIdAttr("UsdPreviewSurface")
    gp_sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.18, 0.20, 0.23))
    gp_sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.85)
    gp_mat.CreateSurfaceOutput().ConnectToSource(gp_sh.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(gp.GetPrim()).Bind(gp_mat)

    def _spawn(path: str, usd_path: Path, xyz: tuple, subprim: str = ""):
        p = stage.DefinePrim(path, "Xform")
        if subprim:
            p.GetReferences().AddReference(str(usd_path), subprim)
        else:
            p.GetReferences().AddReference(str(usd_path))
        xf = UsdGeom.Xformable(p)
        xf.ClearXformOpOrder()
        xf.AddTranslateOp().Set(Gf.Vec3d(*xyz))
        return p

    # 1) 왼쪽: AMR + 상판만 (팔 prim 및 arm_base_joint 비활성화)
    amr_only = _spawn("/World/AMR_With_Stand", mm_usd, (-1.25, 0.0, 0.0))
    for sub in ("m0609_2fgp20", "joints/arm_base_joint", "ROS_Sensors", "ROS_Odometry"):
        sp = stage.GetPrimAtPath(f"{amr_only.GetPath()}/{sub}")
        if sp.IsValid():
            sp.SetActive(False)

    # 2) 가운데: 합체 Arm AMR (mobile_manipulator_m0609c.usd 전체)
    _spawn("/World/Combined_Arm_AMR", mm_usd, (0.0, 0.0, 0.0))

    # 3) 오른쪽: 로봇팔 단독 원본 (M0609 + 2FGP20 곡면, 팀원 기준 바닥 오프셋 0.04525m)
    arm_only = _spawn(
        "/World/Arm_Only_M0609C",
        arm_world_usd,
        (1.25, 0.0, 0.04525),
        subprim="/World/ArmComparison/M0609",
    )
    # 03번은 물리 비교 시에도 World에 고정된 채로 비교 가능 (원본 그대로 유지)
    _ = arm_only

    # 콜라이더 와이어프레임 표시 설정 (1 = Selected, 2 = All)
    if enable_collider_viz:
        carb.settings.get_settings().set("/persistent/physics/visualizationDisplayColliders", 2)

    set_camera_view(eye=[0.0, -3.2, 1.35], target=[0.0, 0.0, 0.52])
    print("[OK] 3종 비교 스테이지 생성 완료: AMR_With_Stand (-1.25m) | Combined_Arm_AMR (0m) | Arm_Only_M0609C (+1.25m)")


if __name__ == "__main__":
    build_comparison_stage(enable_collider_viz=True)
