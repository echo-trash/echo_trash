"""[1단계: 초기 환경 세팅 & 현재 월드 그룹 리스팅]

VS Code Isaac Sim 익스텐션(또는 Script Editor)에서 이미 열린 Stage를 대상으로 실행합니다.
1. 현재 월드(/World)에 이미 존재하는 오브젝트들을 역할별 그룹으로 분류해 출력합니다.
2. PhysicsScene, 기본 조명(DistantLight), GroundPlane, Corridor가 '없을 때만' 생성합니다.
   (기존에 다른 팀원이나 사용자가 배치한 오브젝트는 건드리지 않습니다.)

[멀티 팀원 동시 작업 구역(Zone) 배분 기준 — GroundPlane 100m x 100m]
- Zone A (원점: x=-10~+10, y=-5~+5) : 메인 복도(corridor_env) 및 주행/통합 테스트
- Zone B (x=20.0, y=0.0 부근)      : 쓰레기 물리·그리퍼 파지·인식 캡처 테스트 (Part 1/3)
- Zone C (x=0.0, y=20.0 부근)      : 모바일 매니퓰레이터/로봇팔 단독 테스트 (Part 1/4)
"""

from pathlib import Path
from typing import Dict, List, Optional

import omni.usd
from isaacsim.core.api.objects import GroundPlane
from pxr import PhysxSchema, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics

# ============================================================
# 상단 설정 상수
# ============================================================
LOAD_CORRIDOR_IF_FOUND = True
CORRIDOR_REL_PATH = "assets/scenes/corridor_env/corridor_env.usd"
CORRIDOR_PRIM_PATH = "/World/Corridor"
GROUND_PRIM_PATH = "/World/defaultGroundPlane"
PHYSICS_SCENE_PATH = "/World/physicsScene"
LIGHT_PRIM_PATH = "/World/DistantLight"
LIGHT_INTENSITY = 2500.0
EVEN_LIGHTING_MODE = True       # True면 전방향 DomeLight만 켜고 직사광/그림자를 꺼서 균일 조명 유지
DOME_LIGHT_PATH = "/World/EvenDomeLight"
DOME_LIGHT_INTENSITY = 650.0


def _find_repo_root() -> Optional[Path]:
    """VS Code 원격 실행(__file__ 없음)까지 고려해 echo_trash 루트를 찾습니다."""
    candidates: List[Path] = []
    if "__file__" in globals():
        candidates.append(Path(__file__).resolve().parents[1])
    home = Path.home()
    candidates.extend([home / "echo_trash", home / "workspace" / "echo_trash"])
    for root in candidates:
        if (root / "assets").is_dir() and (root / "isaac_sim").is_dir():
            return root
    return None


def list_world_groups(stage: Usd.Stage) -> Dict[str, List[str]]:
    """현재 /World 직계 Prim들을 역할별 그룹으로 분류해 반환하고 콘솔에 출력합니다."""
    groups: Dict[str, List[str]] = {
        "Physics": [],
        "Lights": [],
        "Ground": [],
        "Corridor": [],
        "Robots": [],
        "TrashBags": [],
        "Others": [],
    }

    world_prim = stage.GetPrimAtPath("/World")
    if not world_prim.IsValid():
        print("[EnvBase] /World 프림이 아직 없습니다.")
        return groups

    for child in world_prim.GetChildren():
        name = child.GetName()
        path = str(child.GetPath())
        type_name = child.GetTypeName()
        low = name.lower()

        if child.IsA(UsdPhysics.Scene) or "physics" in low:
            groups["Physics"].append(path)
        elif "Light" in type_name or "light" in low:
            groups["Lights"].append(path)
        elif "ground" in low:
            groups["Ground"].append(path)
        elif "corridor" in low:
            groups["Corridor"].append(path)
        elif any(k in low for k in ("robot", "arm", "tray", "gripper", "m0609", "ranger", "rig")):
            groups["Robots"].append(path)
        elif "trash" in low or "bag" in low:
            # TrashBags 컨테이너가 있으면 하위 봉투 개수/목록도 함께 표시
            sub_names = [c.GetName() for c in child.GetChildren()]
            label = f"{path} ({len(sub_names)}개: {sub_names})" if sub_names else path
            groups["TrashBags"].append(label)
        else:
            groups["Others"].append(f"{path} [{type_name}]")

    print("\n=== [EnvBase] 현재 월드 오브젝트 그룹 리스팅 ===")
    for group_name, items in groups.items():
        if items:
            print(f"  - {group_name} ({len(items)}): {items}")
        else:
            print(f"  - {group_name} (0): 없음")
    print("==================================================\n")
    return groups


def _has_any_light(stage: Usd.Stage) -> bool:
    """스테이지 내에 조명 프림이 하나라도 있는지 확인합니다."""
    for prim in stage.Traverse():
        if "Light" in prim.GetTypeName():
            return True
    return False


def _has_ground_plane(stage: Usd.Stage) -> bool:
    """GroundPlane 계열 프림이 이미 있는지 확인합니다."""
    for prim in stage.Traverse():
        low = prim.GetName().lower()
        if "groundplane" in low or prim.GetPath() == Sdf.Path(GROUND_PRIM_PATH):
            return True
    return False


def _has_corridor(stage: Usd.Stage) -> bool:
    """Corridor 계열 프림이 이미 있는지 확인합니다."""
    world_prim = stage.GetPrimAtPath("/World")
    if not world_prim.IsValid():
        return False
    for child in world_prim.GetChildren():
        if "corridor" in child.GetName().lower():
            return True
    return False


def ensure_base_environment() -> Usd.Stage:
    """없는 기본 환경 요소(Physics, Light, Ground, Corridor)만 생성합니다."""
    usd_ctx = omni.usd.get_context()
    stage = usd_ctx.get_stage()
    if stage is None:
        usd_ctx.new_stage()
        stage = usd_ctx.get_stage()

    # 0) 기존 월드 상태 먼저 리스팅
    print("[EnvBase] 초기 환경 점검 시작 (기존 오브젝트 유지)")
    list_world_groups(stage)

    # 1) /World 루트 보장
    if not stage.GetPrimAtPath("/World").IsValid():
        UsdGeom.Xform.Define(stage, "/World")
        print("[EnvBase] 생성: /World")

    # 2) PhysicsScene 없으면 생성
    has_physics = any(p.IsA(UsdPhysics.Scene) for p in stage.Traverse())
    if not has_physics:
        scene = UsdPhysics.Scene.Define(stage, PHYSICS_SCENE_PATH)
        scene.CreateGravityDirectionAttr().Set((0.0, 0.0, -1.0))
        scene.CreateGravityMagnitudeAttr().Set(9.81)
        physx_scene = PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim())
        physx_scene.CreateEnableGPUDynamicsAttr().Set(True)
        physx_scene.CreateBroadphaseTypeAttr().Set("GPU")
        physx_scene.CreateTimeStepsPerSecondAttr().Set(120)
        print(f"[EnvBase] 생성: {PHYSICS_SCENE_PATH}")
    else:
        print("[EnvBase] 유지: 기존 PhysicsScene 사용")

    # 3) 조명 없으면 생성 + EVEN_LIGHTING_MODE 시 전방향 균일 DomeLight 보장 및 진한 그림자 완화
    if not _has_any_light(stage):
        if EVEN_LIGHTING_MODE:
            dome = UsdLux.DomeLight.Define(stage, DOME_LIGHT_PATH)
            dome.CreateIntensityAttr(DOME_LIGHT_INTENSITY)
            print(f"[EnvBase] 생성: {DOME_LIGHT_PATH} (균일 조명)")
        else:
            light = UsdLux.DistantLight.Define(stage, LIGHT_PRIM_PATH)
            light.CreateIntensityAttr(LIGHT_INTENSITY)
            UsdGeom.XformCommonAPI(light.GetPrim()).SetRotate((315.0, 0.0, 30.0))
            print(f"[EnvBase] 생성: {LIGHT_PRIM_PATH}")
    else:
        print("[EnvBase] 유지: 기존 Light 사용")
        if EVEN_LIGHTING_MODE:
            dome = UsdLux.DomeLight.Define(stage, DOME_LIGHT_PATH)
            dome.CreateIntensityAttr(DOME_LIGHT_INTENSITY)
            print(f"[EnvBase] 적용: {DOME_LIGHT_PATH} (균일 조명 intensity={DOME_LIGHT_INTENSITY})")
            for p in stage.Traverse():
                if p.IsA(UsdLux.DistantLight) or p.IsA(UsdLux.RectLight) or p.IsA(UsdLux.SphereLight):
                    UsdLux.LightAPI(p).CreateIntensityAttr(0.0)
                    UsdLux.ShadowAPI.Apply(p).CreateShadowEnableAttr(False)
            print("[EnvBase] 기존 직사광 강도 0 및 그림자 비활성화 (EVEN_LIGHTING_MODE)")

    # 4) GroundPlane 없으면 생성 (기존 바닥이 작아 Zone B/C에서 끊기는 경우를 위해 200m 확장 바닥도 보장)
    if not _has_ground_plane(stage):
        GroundPlane(
            prim_path=GROUND_PRIM_PATH,
            size=200.0,
            z_position=0.0,
        )
        print(f"[EnvBase] 생성: {GROUND_PRIM_PATH} (200m)")
    else:
        print("[EnvBase] 유지: 기존 GroundPlane 사용")
        ext_ground_path = "/World/ExtendedGroundPlane"
        if not stage.GetPrimAtPath(ext_ground_path).IsValid():
            GroundPlane(
                prim_path=ext_ground_path,
                size=200.0,
                z_position=-0.002,
            )
            print(f"[EnvBase] 확장 바닥 생성: {ext_ground_path} (200m, z=-0.002)")

    # 5) Corridor 없으면 (에셋 파일이 존재할 때만) 생성
    if not _has_corridor(stage) and LOAD_CORRIDOR_IF_FOUND:
        repo_root = _find_repo_root()
        if repo_root is not None:
            corridor_usd = repo_root / CORRIDOR_REL_PATH
            if corridor_usd.is_file():
                corridor_xf = UsdGeom.Xform.Define(stage, CORRIDOR_PRIM_PATH)
                corridor_xf.GetPrim().GetReferences().AddReference(str(corridor_usd))
                print(f"[EnvBase] 생성: {CORRIDOR_PRIM_PATH} <- {corridor_usd}")
            else:
                print(f"[EnvBase] 스킵: 복도 USD 미존재 ({corridor_usd}) -> Ground 환경으로 진행")
    elif _has_corridor(stage):
        print("[EnvBase] 유지: 기존 Corridor 사용")

    # 최종 상태 다시 리스팅
    list_world_groups(stage)
    return stage


if __name__ in ("__main__", "isaacsim.code_editor.vscode.extension") or "__file__" not in globals():
    ensure_base_environment()
