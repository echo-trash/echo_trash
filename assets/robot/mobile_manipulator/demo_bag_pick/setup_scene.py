# 1단계: 복도 씬 열기 + Tray AMR / Arm AMR(M1013A + 2FGP20 + 손목 D455) 배치 (세션 레이어, 원본 수정 없음)
import builtins, carb, omni.usd, omni.timeline
import os
from pathlib import Path
def _repo_root():
    # 저장소 루트: ECHO_TRASH_ROOT 환경변수 우선, 없으면 이 파일 위치(…/assets/robot/mobile_manipulator/demo_bag_pick/)에서 4단계 위
    if os.environ.get("ECHO_TRASH_ROOT"):
        return Path(os.environ["ECHO_TRASH_ROOT"]).resolve()
    f = globals().get("__file__")
    if f:
        return Path(f).resolve().parents[4]
    raise RuntimeError("ECHO_TRASH_ROOT 환경변수를 저장소 루트로 지정하세요")
ROOT = _repo_root()
from pxr import Usd, UsdGeom, UsdLux, Gf, PhysxSchema
carb.settings.get_settings().set("/app/omni.graph.scriptnode/opt_in", True)
tl = omni.timeline.get_timeline_interface(); tl.stop()
for k in ("_pick_sub", "_avoid_sub", "_fold_sub", "_drive_sub", "_m1013_sub"):
    s = getattr(builtins, k, None)
    if s is not None: s.unsubscribe(); setattr(builtins, k, None)
for k in ("_depth_rp", "_depth_annot"): setattr(builtins, k, None)
ctx = omni.usd.get_context(); ctx.open_stage(str(ROOT / "assets/scenes/corridor_env/corridor_env.usd"))
st = ctx.get_stage(); st.SetEditTarget(Usd.EditTarget(st.GetSessionLayer()))
PhysxSchema.PhysxSceneAPI.Apply(st.GetPrimAtPath("/physicsScene")).CreateTimeStepsPerSecondAttr(120)
UsdLux.DomeLight.Define(st, "/World/TestDome").CreateIntensityAttr(800)
for path, usd, xy, yaw in [("/World/tray_amr", "tray_amr/tray_amr.usd", (-7.748, 2.840), 0.0),   # 엘리베이터 앞 (spawn_bags 가 Arm 옆으로 옮김),
                           ("/World/arm_amr", "mobile_manipulator/mobile_manipulator.usd", (-2.5, -1.7), 180.0)]:
    r = st.DefinePrim(path, "Xform"); r.GetReferences().AddReference(str(ROOT / "assets/robot" / usd))
    xf = UsdGeom.Xformable(r); xf.ClearXformOpOrder(); xf.AddTranslateOp().Set(Gf.Vec3d(xy[0], xy[1], 0.0)); xf.AddRotateZOp().Set(yaw)
from isaacsim.core.utils.viewports import set_camera_view
set_camera_view(eye=[-0.8, -0.2, 2.0], target=[-2.5, -1.7, 0.8])
print("scene ready")
