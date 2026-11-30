"""changro_pjt 의 changro_world.usd 에서 '맵만' 뽑아 assets/scenes/changro_map/changro_map.usd 로 저장 (11-30).

- 남기는 것: physicsScene, 바닥/조명, /World/Physics_Materials, /World/Corridor_All (복도 + 흰 바닥 + 현관문 3개)
- 빼는 것: changro 의 로봇 2대(옛 설정·저장된 시뮬 상태 포함), 봉투, /Render (런타임 렌더 설정이 저장돼 경고 유발)
- 텍스처 상대 경로를 새 위치 기준으로 고침
사용 (Isaac 없이):
  d=~/isaacsim/extscache/omni.usd.libs-1.0.1+69cbf6ad.lx64.r.cp311
  PYTHONPATH=$d LD_LIBRARY_PATH=$d/bin ~/isaacsim/python.sh assets/scenes/changro_map/extract_changro_map.py <changro_world.usd>
"""
import os
import sys
from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdGeom, UsdUtils

HERE = Path(__file__).resolve().parent
OUT = HERE / "changro_map.usd"
DROP = ["/World/tray_amr", "/World/arm_amr_m0609c", "/World/arm_amr", "/World/TrashBags", "/Render"]

src = Path(sys.argv[1]).resolve()
src_dir = src.parent
lay = Sdf.Layer.FindOrOpen(str(src))
out = Sdf.Layer.CreateNew(str(OUT))
out.TransferContent(lay)
for p in DROP:
    sp = out.GetPrimAtPath(p)
    if sp:
        parent = out.GetPrimAtPath(Sdf.Path(p).GetParentPath()) or out.pseudoRoot
        del parent.nameChildren[sp.name]
        print("제거:", p)


def _fix(path: str) -> str:
    # 원본 위치(changro_world/) 기준 상대 경로 → 새 위치 기준
    if not path or not path.startswith("."):
        return path
    abs_p = (src_dir / path).resolve()
    return os.path.relpath(abs_p, HERE) if abs_p.exists() else path


UsdUtils.ModifyAssetPaths(out, _fix)
out.Save()
print("저장:", OUT)

# 문 위치 (다음 단계 목표 좌표용)
st = Usd.Stage.Open(str(OUT))
cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
for d in st.GetPrimAtPath("/World/Corridor_All/Doors").GetChildren():
    r = cache.ComputeWorldBound(d).ComputeAlignedRange()
    c = (r.GetMin() + r.GetMax()) / 2
    print(f"문 {d.GetName()}: 중심 ({c[0]:.3f}, {c[1]:.3f}), 크기 {tuple(round(v, 3) for v in r.GetSize())}")
missing = [a for a in UsdUtils.ComputeAllDependencies(str(OUT))[2]]
print("못 찾은 참조:", missing)
