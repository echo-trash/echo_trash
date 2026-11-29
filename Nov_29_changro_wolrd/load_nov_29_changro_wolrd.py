"""원클릭으로 Nov_29_changro_wolrd 씬을 Isaac Sim에 열고 초기 물리/포크레인 자세를 세팅하는 로더.

사용법 (Isaac Sim Script Editor / VS Code Isaac Sim 확장 / run_remote.py):
  - Nov_29_changro_wolrd.usd 오픈
  - 60Hz 물리, 흰색 복도 바닥 정지 마찰(us=0.85, ud=0.70, max) 바인딩
  - Play 전 정지 화면부터 정면 포크레인 자세(j1=0°, j2=-22°, j3=112°, j4=0°, j5=0°, j6=0°) 자동 세팅
"""

import os
from pathlib import Path

import carb
import numpy as np
import omni.timeline
import omni.usd
from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics, UsdShade

ARM_PRIM_PATH = "/World/arm_amr/m0609_2fgp20"
CRANE_INIT_DEG = {
    "joint_1": 0.0,
    "joint_2": -22.0,
    "joint_3": 112.0,
    "joint_4": 0.0,
    "joint_5": 0.0,
    "joint_6": 0.0,
}
ARM_CHAIN = [
    "Model/base_link", "Model/link_1", "Model/link_2", "Model/link_3",
    "Model/link_4", "Model/link_5", "Model/link_6", "Model/tool0", "Tool_2FGP20/Housing",
]


class Nov29ChangroWorldTask:
    """Nov_29_changro_wolrd 스테이지 로드, 바닥 마찰 및 정면 포크레인 초기 자세 구성을 담당하는 Task."""

    def __init__(self, usd_path: Path) -> None:
        self.usd_path = usd_path.resolve()
        if not self.usd_path.is_file():
            raise FileNotFoundError(f"USD 파일을 찾을 수 없습니다: {self.usd_path}")

    @staticmethod
    def _apply_floor_friction(stage) -> int:
        mat_prim = stage.DefinePrim("/World/Physics_Materials/RubberFloorMat", "Material")
        mat = UsdShade.Material(mat_prim)
        pmat = UsdPhysics.MaterialAPI.Apply(mat_prim)
        pmat.CreateStaticFrictionAttr(0.85)
        pmat.CreateDynamicFrictionAttr(0.70)
        pmat.CreateRestitutionAttr(0.02)
        PhysxSchema.PhysxMaterialAPI.Apply(mat_prim).CreateFrictionCombineModeAttr("max")

        bound = 0
        for p in stage.Traverse():
            path = str(p.GetPath())
            if ("WhiteCorridorFloor" in path or "defaultGroundPlane" in path) and p.HasAPI(UsdPhysics.CollisionAPI):
                UsdShade.MaterialBindingAPI.Apply(p).Bind(mat, UsdShade.Tokens.weakerThanDescendants, "physics")
                bound += 1
        return bound

    @staticmethod
    def _apply_preplay_crane_pose(stage) -> None:
        for p in stage.Traverse():
            if str(p.GetPath()).startswith(ARM_PRIM_PATH) and p.GetName() in CRANE_INIT_DEG and p.IsA(UsdPhysics.RevoluteJoint):
                val = CRANE_INIT_DEG[p.GetName()]
                UsdPhysics.DriveAPI.Apply(p, "angular").CreateTargetPositionAttr().Set(val)
                sa = PhysxSchema.JointStateAPI.Apply(p, "angular")
                sa.CreatePositionAttr().Set(val)
                sa.CreateVelocityAttr().Set(0.0)

        b2j = {}
        for p in stage.Traverse():
            if str(p.GetPath()).startswith(ARM_PRIM_PATH) and p.IsA(UsdPhysics.Joint):
                j = UsdPhysics.Joint(p)
                b0, b1 = j.GetBody0Rel().GetTargets(), j.GetBody1Rel().GetTargets()
                if b0 and b1:
                    b2j[(str(b0[0]), str(b1[0]))] = p

        def make_M(pos, q):
            M = Gf.Matrix4d(1.0)
            M.SetRotate(Gf.Quatd(q))
            M.SetTranslateOnly(Gf.Vec3d(pos))
            return M

        def ax_M(axis, deg):
            vec = {"X": Gf.Vec3d(1, 0, 0), "Y": Gf.Vec3d(0, 1, 0), "Z": Gf.Vec3d(0, 0, 1)}[axis]
            M = Gf.Matrix4d(1.0)
            M.SetRotate(Gf.Rotation(vec, deg))
            return M

        def gf2np(M):
            return np.array(M, dtype=float).T

        def np2gf(M):
            return Gf.Matrix4d(*M.T.flatten().tolist())

        xc = UsdGeom.XformCache(0)
        base_prim = stage.GetPrimAtPath(f"{ARM_PRIM_PATH}/{ARM_CHAIN[0]}")
        if not base_prim.IsValid():
            return
        T_cur = gf2np(xc.GetLocalToWorldTransform(base_prim))

        for a, b in zip(ARM_CHAIN[:-1], ARM_CHAIN[1:]):
            key = (f"{ARM_PRIM_PATH}/{a}", f"{ARM_PRIM_PATH}/{b}")
            if key not in b2j:
                continue
            jp = b2j[key]
            j = UsdPhysics.Joint(jp)
            J0 = gf2np(make_M(j.GetLocalPos0Attr().Get(), j.GetLocalRot0Attr().Get()))
            J1 = gf2np(make_M(j.GetLocalPos1Attr().Get(), j.GetLocalRot1Attr().Get()))
            if jp.IsA(UsdPhysics.RevoluteJoint):
                rj = UsdPhysics.RevoluteJoint(jp)
                deg = CRANE_INIT_DEG.get(jp.GetName(), 0.0)
                T_cur = T_cur @ J0 @ gf2np(ax_M(rj.GetAxisAttr().Get(), deg)) @ np.linalg.inv(J1)
            else:
                T_cur = T_cur @ J0 @ np.linalg.inv(J1)

            cp = stage.GetPrimAtPath(f"{ARM_PRIM_PATH}/{b}")
            xc.Clear()
            T_local = np.linalg.inv(gf2np(xc.GetLocalToWorldTransform(cp.GetParent()))) @ T_cur
            gf_l = np2gf(T_local)
            xf = UsdGeom.Xformable(cp)
            xf.ClearXformOpOrder()
            xf.AddTranslateOp().Set(gf_l.ExtractTranslation())
            xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(gf_l.ExtractRotationQuat())

    def load(self) -> bool:
        carb.settings.get_settings().set("/app/omni.graph.scriptnode/opt_in", True)
        omni.timeline.get_timeline_interface().stop()
        ok = omni.usd.get_context().open_stage(str(self.usd_path))
        if ok:
            st = omni.usd.get_context().get_stage()
            st.SetEditTarget(Usd.EditTarget(st.GetSessionLayer()))
            phys = st.GetPrimAtPath("/physicsScene")
            if phys and phys.IsValid():
                PhysxSchema.PhysxSceneAPI.Apply(phys).CreateTimeStepsPerSecondAttr(60)
            bound = self._apply_floor_friction(st)
            self._apply_preplay_crane_pose(st)
            try:
                from isaacsim.core.utils.viewports import set_camera_view

                set_camera_view(eye=[-6.9, -0.8, 3.5], target=[-6.9, 2.6, 0.4])
            except Exception:
                pass
            print(f"[Nov_29_changro_wolrd] floor_friction_bound={bound} (us=0.85, ud=0.70), crane pose ready")
        return bool(ok)


def _resolve_usd_path() -> Path:
    if os.environ.get("ECHO_TRASH_REPO"):
        return (
            Path(os.environ["ECHO_TRASH_REPO"]).expanduser()
            / "Nov_29_changro_wolrd"
            / "Nov_29_changro_wolrd.usd"
        )
    if "__file__" in globals():
        return Path(__file__).resolve().parent / "Nov_29_changro_wolrd.usd"
    for cand in (
        Path.home() / "echo_trash" / "Nov_29_changro_wolrd" / "Nov_29_changro_wolrd.usd",
        Path.home() / "workspace" / "echo_trash" / "Nov_29_changro_wolrd" / "Nov_29_changro_wolrd.usd",
    ):
        if cand.is_file():
            return cand
    raise FileNotFoundError("ECHO_TRASH_REPO 환경변수를 echo_trash 저장소 루트로 지정하세요.")


def main() -> None:
    task = Nov29ChangroWorldTask(_resolve_usd_path())
    ok = task.load()
    print(f"[Nov_29_changro_wolrd] open_stage={ok} ({task.usd_path})")


if __name__ in ("__main__", "isaacsim.code_editor.vscode.extension"):
    main()
