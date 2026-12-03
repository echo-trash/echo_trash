"""changro_map.usd: 가로 복도 동쪽 끝 회색 가벽(PartitionWall)에 '1번 방·2번 방이 쭉 이어지는 복도' 사진 붙이기 (12-03, 사용자 요청).

진짜 복도가 아니라 트릭아트(사진) — 착각용:
  - 가벽은 그대로 (보이고, 충돌체 그대로) → 주행·Nav2 지도·라이다 스캔 모두 예전과 같음.
  - 가벽 앞면(x -0.5) 바로 앞 1 mm 에 사진 판(CorridorPhoto, 충돌체 없음)만 하나 추가.
  - 사진 = textures/corridor_photo.jpg (render_corridor_photo.py 로 Isaac 에서 렌더: 문1·문2 를 5 m 마다 복제한 40 m 복도).
    시점 = 복도 가운데(y -1.704)·높이 1.56 m·가벽에서 4.5 m (x -5.0). 이 근처에서 볼 때 진짜 복도처럼 이어져 보이고,
    옆으로 비스듬히 볼수록 '그림'인 게 티 남.
  - 명암: 사진은 톤매핑 전 HDR 값(÷ PHOTO_K, sRGB 저장). 자체발광(emissive)으로만 보여 줌 (장면 조명 두 번 안 받고, 반사광 0)
    → 진짜 벽·바닥과 같은 노출·톤매핑을 한 번만 거침. 발광 배율 = PHOTO_K × CALIB (CALIB = Isaac 에서 경계 앞뒤 밝기 재서 맞춤)
  - 사진에 들어 있는 것: 1번·2번 방 문(5 m 간격), 소화기(문 사이 번갈아), 진짜 벽과 같은 무늬 위치·걸레받이

좌표 (월드 m): 가로 복도 안쪽 면 y -3.144(남, 문2 벽) ~ -0.264(북, 문1 벽), 벽 높이 3.118, 가벽 앞면 x -0.5

사용 (Isaac 없이, 맵 파일 직접 수정 — add_elevator.py 와 같은 방식. 여러 번 실행해도 결과 같음):
  d=~/isaacsim/extscache/omni.usd.libs-1.0.1+69cbf6ad.lx64.r.cp311
  PYTHONPATH=$d LD_LIBRARY_PATH=$d/bin ~/isaacsim/python.sh assets/scenes/changro_map/add_corridor_photo.py
  되돌리기: 같은 명령 + --remove
"""
import sys
from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

CA = "/World/Corridor_All"
PHOTO = CA + "/CorridorPhoto"
MAT = CA + "/Looks/CorridorPhotoMat"
TEX = "./textures/corridor_photo.jpg"      # changro_map.usd 기준 상대 경로
Y_N, Y_S, H = -0.264, -3.144, 3.118
X_FACE = -0.501                            # 가벽 앞면(-0.5)보다 1 mm 앞
PHOTO_K = 0.7080                           # render_corridor_photo.py 가 /tmp/corridor_photo_k.txt 에 쓴 값
CALIB = (0.899, 0.897, 0.893)              # R, G, B 보정 (12-03 Isaac, 천장·다운라이트·흰 벽 상태: 가벽 경계 앞뒤 바닥·벽 HDR 비교, 차이 ±0.5%)


def add_corridor_photo(st: Usd.Stage, tex: str = TEX, calib=CALIB) -> list:
    for p in (PHOTO, MAT):
        if st.GetPrimAtPath(p):
            st.RemovePrim(p)
    # 재질: 사진을 자체발광으로 (diffuse 검정)
    mat = UsdShade.Material.Define(st, MAT)
    rd = UsdShade.Shader.Define(st, MAT + "/st")
    rd.CreateIdAttr("UsdPrimvarReader_float2")
    rd.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    tx = UsdShade.Shader.Define(st, MAT + "/Photo")
    tx.CreateIdAttr("UsdUVTexture")
    tx.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(tex)
    tx.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
    tx.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("clamp")
    tx.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("clamp")
    tx.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(*[PHOTO_K * c for c in calib], 1))
    tx.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(rd.ConnectableAPI(), "result")
    tx.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
    sf = UsdShade.Shader.Define(st, MAT + "/PreviewSurface")
    sf.CreateIdAttr("UsdPreviewSurface")
    sf.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0, 0, 0))
    sf.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(1.0)
    sf.CreateInput("useSpecularWorkflow", Sdf.ValueTypeNames.Int).Set(1)          # 반사광 0 → 사진 위에 번들거림 없음
    sf.CreateInput("specularColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0, 0, 0))
    sf.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tx.ConnectableAPI(), "rgb")
    mat.CreateSurfaceOutput().ConnectToSource(sf.ConnectableAPI(), "surface")

    # 사진 판: 부모(Corridor_All) 변환 상쇄 → 월드 좌표. 앞면이 -x(복도 쪽)를 봄
    #   사진 왼쪽 = 북(문1, y -0.264), 오른쪽 = 남(문2, y -3.144) — 렌더 카메라와 같은 방향
    root = UsdGeom.Xform.Define(st, PHOTO)
    root.ClearXformOpOrder()      # 맵 파일에 이미 있을 때(세션 레이어에서 다시 붙일 때) xformOp 중복 방지
    root.AddTransformOp().Set(UsdGeom.Xformable(st.GetPrimAtPath(CA)).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).GetInverse())
    m = UsdGeom.Mesh.Define(st, PHOTO + "/Panel")
    m.CreatePointsAttr([Gf.Vec3f(X_FACE, Y_N, 0), Gf.Vec3f(X_FACE, Y_S, 0), Gf.Vec3f(X_FACE, Y_S, H), Gf.Vec3f(X_FACE, Y_N, H)])
    m.CreateFaceVertexCountsAttr([4])
    m.CreateFaceVertexIndicesAttr([0, 1, 2, 3])              # 반시계 (-x 쪽에서 볼 때) → 법선 -x
    m.CreateNormalsAttr([Gf.Vec3f(-1, 0, 0)] * 4); m.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    m.CreateExtentAttr([Gf.Vec3f(X_FACE, Y_S, 0), Gf.Vec3f(X_FACE, Y_N, H)])
    UsdGeom.PrimvarsAPI(m).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex).Set(
        [Gf.Vec2f(0, 0), Gf.Vec2f(1, 0), Gf.Vec2f(1, 1), Gf.Vec2f(0, 1)])
    UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(mat)
    return [f"CorridorPhoto 사진 판 (x {X_FACE}, y {Y_S}~{Y_N}, z 0~{H}, 충돌체 없음) ← {tex}", "PartitionWall 그대로 (보임·충돌)"]


def remove_corridor_photo(st: Usd.Stage) -> list:
    done = []
    for p in (PHOTO, MAT):
        if st.GetPrimAtPath(p):
            st.RemovePrim(p); done.append(f"{p} 삭제")
    return done


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    out = Path(args[0]) if args else Path(__file__).resolve().parent / "changro_map.usd"
    st = Usd.Stage.Open(str(out))
    for line in (remove_corridor_photo if "--remove" in sys.argv else add_corridor_photo)(st):
        print(" -", line)
    st.GetRootLayer().Save()
    print("저장:", out)
