"""changro_map.usd: 복도 벽 + 가벽(PartitionWall) 색을 진한 회색 하나로 통일 (12-03, 사용자 요청).

바꾸는 것 (모양·충돌체는 그대로, 색만):
  - 복도 메시 벽 재질 2개 (OmniPBR):
      Formica_Laminate_Light_6  벽 안쪽 면 나뭇결 라미네이트 → 텍스처 빼고 진한 회색
      material                  벽 일부 면(하늘색 얼룩처럼 보이던 면)·걸레받이 윗면 → 같은 진한 회색
  - PartitionWall: 재질이 없어 기본 회색이었음 → 같은 진한 회색 재질 연결
  바닥(WhiteCorridorFloor)·문·걸레받이(Suede_Brown)·천장은 그대로.
⚠ 벽이 어두워지면 벽에서 튕기는 빛이 줄어 바닥도 조금 어두워짐 → add_apartment_ceiling.LIGHT_INTENSITY 는 이 색 기준으로 맞춘 값.
⚠ 가벽 사진(textures/corridor_photo.jpg)도 이 색으로 다시 찍은 것이어야 경계가 이어짐 (render_corridor_photo.py 가 같은 재질을 씀).

사용 (Isaac 없이, 맵 파일 직접 수정 — 여러 번 실행해도 결과 같음):
  d=~/isaacsim/extscache/omni.usd.libs-1.0.1+69cbf6ad.lx64.r.cp311
  PYTHONPATH=$d LD_LIBRARY_PATH=$d/bin ~/isaacsim/python.sh assets/scenes/changro_map/set_corridor_wall_color.py
"""
import sys
from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdShade

CA = "/World/Corridor_All"
WALL_GRAY = (0.11, 0.11, 0.115)               # 진한 회색 (선형값, 화면에서 약 #5c5c5e)
WALL_ROUGH = 0.75
CORRIDOR_LOOKS = CA + "/Corridor/Looks"
WALL_MATERIALS = ("Formica_Laminate_Light_6", "material")
PARTITION = CA + "/PartitionWall"
PARTITION_MAT = CA + "/Looks/WallDarkGrayMat"


def set_wall_color(st: Usd.Stage, rgb=WALL_GRAY) -> list:
    done = []
    for name in WALL_MATERIALS:
        sh = UsdShade.Shader(st.GetPrimAtPath(f"{CORRIDOR_LOOKS}/{name}/{name}"))
        if not sh:
            raise RuntimeError(f"셰이더 없음: {CORRIDOR_LOOKS}/{name}/{name}")
        sh.CreateInput("diffuse_color_constant", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
        sh.CreateInput("diffuse_texture", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(""))   # 나뭇결 텍스처 끔
        sh.CreateInput("reflection_roughness_constant", Sdf.ValueTypeNames.Float).Set(WALL_ROUGH)
        done.append(f"{name} → {rgb}")
    # 가벽: 같은 색 재질 (UsdPreviewSurface, OmniPBR 과 같은 색값)
    m = UsdShade.Material.Define(st, PARTITION_MAT)
    s = UsdShade.Shader.Define(st, PARTITION_MAT + "/S"); s.CreateIdAttr("UsdPreviewSurface")
    s.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
    s.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(WALL_ROUGH)
    m.CreateSurfaceOutput().ConnectToSource(s.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(st.GetPrimAtPath(PARTITION)).Bind(m)
    done.append(f"PartitionWall → {rgb}")
    return done


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    out = Path(args[0]) if args else Path(__file__).resolve().parent / "changro_map.usd"
    st = Usd.Stage.Open(str(out))
    for line in set_wall_color(st):
        print(" -", line)
    st.GetRootLayer().Save()
    print("저장:", out)
