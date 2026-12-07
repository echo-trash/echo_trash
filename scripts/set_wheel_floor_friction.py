#!/usr/bin/env python3
"""로봇 바퀴 · 씬 바닥 충돌체에 물리 마찰 재질을 명시적으로 연결 (12-07)

왜 필요?
  - 지금까지 바퀴(Cylinder 충돌체)와 바닥에는 물리 재질이 없어서 PhysX 기본값(정지·운동 마찰 0.5)으로 돌았음.
    바닥에 붙어 있던 WhiteFloorMat 등은 '보이는' 재질이라 마찰 값이 없음 → 의도한 값이 아니었음.
  - 고무·우레탄 바퀴 ↔ 광택 타일 실제 범위(약 0.4~0.7, WORKLOG 38)에 들도록 값을 직접 지정.
    마찰을 크게 올려 밀림을 가리지 않음 (밀림의 진짜 원인은 문짝 강체·바닥 상자 충돌체였음, WORKLOG 39·40).
  - PhysX 마찰 결합 = 두 재질의 평균(average, 기본). 바퀴 0.8/0.7 + 바닥 0.5/0.4 → 실제 접촉 0.65/0.55 (기존 기본값 0.5/0.5 보다 약간 높음).

대상
  - 로봇 USD: 이름이 *_wheel_link 인 링크 아래 충돌체 (조향 링크·팔 링크는 안 건드림)
  - 씬 USD : 마지막 이름에 'floor' 가 들어간 충돌체 (복도 바닥·엘리베이터 카/피트 바닥·집하장 바닥) + 무한 바닥 Plane

로봇을 build_robot.py / build_tray_amr.py 로 다시 만들면 재질이 빠지므로 → 그 뒤 이 스크립트를 한 번 더 실행.

실행 (저장소 루트):
  python3 scripts/set_wheel_floor_friction.py           # 기본 로봇 3개 + 씬 4개에 적용 (이미 있으면 값만 갱신)
  python3 scripts/set_wheel_floor_friction.py --check   # 바꾸지 않고 연결 상태만 출력
  (pxr 이 없으면 ~/isaacsim(또는 $ISAAC_PATH)의 USD 라이브러리로 자동 재실행)
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# ---- 마찰 값 (단위 없음, 정지 / 운동 / 반발) ----
WHEEL_STATIC, WHEEL_DYNAMIC, WHEEL_RESTITUTION = 0.8, 0.7, 0.0   # 고무·우레탄 타이어
FLOOR_STATIC, FLOOR_DYNAMIC, FLOOR_RESTITUTION = 0.5, 0.4, 0.0   # 광택 타일·대리석 복도
COMBINE_MODE = "average"                                         # PhysX 기본과 같게 명시 (두 재질 평균)

ROBOT_USDS = (
    "assets/robot/mobile_manipulator/mobile_manipulator_m0609c.usd",   # 최종 Arm AMR (M0609)
    "assets/robot/tray_amr/tray_amr.usd",                              # Tray AMR
    "assets/robot/mobile_manipulator/mobile_manipulator.usd",          # 예전 후보 (M1013, setup_scene m1013a)
)
SCENE_USDS = (
    "assets/scenes/changro_map/changro_map.usd",                       # 기본 맵
    "assets/scenes/corridor_env/corridor_env.usd",
    "map/corridor_env.usd",
    "second_floor/corridor_env.usd",
)
WHEEL_MAT_NAME = "WheelRubber"
FLOOR_MAT_PATH = "/World/Physics_Materials/FloorTile"


def _ensure_pxr():
    """pxr 가 없으면 Isaac Sim 의 USD 라이브러리 경로를 잡아 Isaac 내장 파이썬으로 자기 자신을 다시 실행."""
    try:
        import pxr  # noqa: F401
        from pxr import PhysxSchema  # noqa: F401
        return
    except ImportError:
        if os.environ.get("_ECHO_PXR_REEXEC"):
            raise
    isaac = Path(os.environ.get("ISAAC_PATH") or Path.home() / "isaacsim")
    libs = sorted(glob.glob(str(isaac / "extscache/omni.usd.libs-*")))
    physx = sorted(glob.glob(str(isaac / "extscache/omni.usd.schema.physx-*")))
    py = isaac / "kit/python/bin/python3"
    if not (libs and physx and py.is_file()):
        sys.exit(f"pxr 없음 + Isaac Sim USD 라이브러리를 못 찾음 ({isaac}). ISAAC_PATH 를 지정하세요.")
    env = dict(os.environ, _ECHO_PXR_REEXEC="1")
    env["PYTHONPATH"] = os.pathsep.join([libs[-1], physx[-1], env.get("PYTHONPATH", "")])
    env["LD_LIBRARY_PATH"] = os.pathsep.join([f"{libs[-1]}/bin", f"{physx[-1]}/bin", env.get("LD_LIBRARY_PATH", "")])
    plug = sorted({str(Path(p).parent) for p in glob.glob(f"{physx[-1]}/**/plugInfo.json", recursive=True)})
    env["PXR_PLUGINPATH_NAME"] = os.pathsep.join(plug + [env.get("PXR_PLUGINPATH_NAME", "")])
    os.execve(str(py), [str(py), str(Path(__file__).resolve()), *sys.argv[1:]], env)


def define_material(stage, path, sf, df, rest):
    """물리 재질 prim 생성(있으면 값만 덮어씀)."""
    from pxr import PhysxSchema, UsdPhysics, UsdShade
    mat = UsdShade.Material.Define(stage, path)
    api = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    api.CreateStaticFrictionAttr().Set(sf)
    api.CreateDynamicFrictionAttr().Set(df)
    api.CreateRestitutionAttr().Set(rest)
    px = PhysxSchema.PhysxMaterialAPI.Apply(mat.GetPrim())
    px.CreateFrictionCombineModeAttr().Set(COMBINE_MODE)
    return mat


def bind(prim, mat):
    """'physics' 용도로 직접 연결 → 화면용(allPurpose) 재질보다 우선."""
    from pxr import UsdShade
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat, UsdShade.Tokens.strongerThanDescendants, "physics")


def bound_friction(prim):
    from pxr import UsdPhysics, UsdShade
    m, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial("physics")
    if not m or not m.GetPrim().HasAPI(UsdPhysics.MaterialAPI):
        return "기본값 0.5/0.5"
    a = UsdPhysics.MaterialAPI(m.GetPrim())
    return f"{a.GetStaticFrictionAttr().Get():.2f}/{a.GetDynamicFrictionAttr().Get():.2f} ({m.GetPath()})"


def wheel_colliders(stage):
    from pxr import Usd, UsdPhysics
    out = []
    for p in stage.Traverse():
        if p.GetName().endswith("_wheel_link") and "steering" not in p.GetName():
            out += [q for q in Usd.PrimRange(p) if q.HasAPI(UsdPhysics.CollisionAPI)]
    return out


def floor_colliders(stage):
    from pxr import UsdPhysics
    return [p for p in stage.Traverse() if p.HasAPI(UsdPhysics.CollisionAPI)
            and (p.GetTypeName() == "Plane" or "floor" in p.GetName().lower())]


def process(rel, kind, check):
    from pxr import Usd
    path = ROOT / rel
    if not path.is_file():
        print(f"[건너뜀] {rel}: 파일 없음")
        return
    stage = Usd.Stage.Open(str(path))
    targets = wheel_colliders(stage) if kind == "robot" else floor_colliders(stage)
    if not targets:
        print(f"[경고] {rel}: 대상 충돌체 0개")
        return
    if not check:
        if kind == "robot":
            root = stage.GetDefaultPrim()
            mat = define_material(stage, f"{root.GetPath()}/Physics_Materials/{WHEEL_MAT_NAME}",
                                  WHEEL_STATIC, WHEEL_DYNAMIC, WHEEL_RESTITUTION)
        else:
            mat = define_material(stage, FLOOR_MAT_PATH, FLOOR_STATIC, FLOOR_DYNAMIC, FLOOR_RESTITUTION)
        for p in targets:
            bind(p, mat)
        stage.GetRootLayer().Save()
    print(f"[{'확인' if check else '적용'}] {rel}: {len(targets)}개")
    for p in targets:
        print(f"    {p.GetPath()}  →  {bound_friction(p)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="바꾸지 않고 연결 상태만 출력")
    a = ap.parse_args()
    _ensure_pxr()
    for rel in ROBOT_USDS:
        process(rel, "robot", a.check)
    for rel in SCENE_USDS:
        process(rel, "scene", a.check)
    if not a.check:
        print(f"바퀴 {WHEEL_STATIC}/{WHEEL_DYNAMIC} + 바닥 {FLOOR_STATIC}/{FLOOR_DYNAMIC} ({COMBINE_MODE}) "
              f"→ 실제 접촉 {(WHEEL_STATIC + FLOOR_STATIC) / 2:.2f}/{(WHEEL_DYNAMIC + FLOOR_DYNAMIC) / 2:.2f}")


if __name__ == "__main__":
    main()
