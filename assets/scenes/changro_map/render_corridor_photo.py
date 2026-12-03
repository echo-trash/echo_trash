"""textures/corridor_photo.jpg 다시 찍기 (12-03). 사진을 바꾸고 싶을 때만 — 평소엔 add_corridor_photo.py 만 쓰면 됨.

Isaac GUI 에서 changro_map.usd 를 연 상태로 실행 (세션 레이어만 씀, 맵 파일 안 바뀜):
  python3 isaac_sim/send_isaac.py assets/scenes/changro_map/render_corridor_photo.py
가벽 너머로 '1번 방(북)·2번 방(남) 문이 5 m 마다 계속 이어지는 복도'를 잠깐 3D 로 세우고 한 장 렌더 → 3D 는 바로 삭제.
  - 문: Door_1_North·Door_2_South 내부 참조 복제. 소화기: 북·남 벽 것을 복제해 문 사이에 번갈아 (5 m 간격)
  - 벽: 진짜 복도와 같은 라미네이트 재질·같은 UV 식 (무늬가 가벽 경계에서 끊기지 않게), 걸레받이 두께·높이 동일
  - 시점: 가벽 앞면(x -0.5)에서 4.5 m (x -5.0), 복도 가운데, 벽 높이 절반. 화각 = 가벽 면에 딱 맞게, 가까운 면 = 가벽 앞면
  - 천장: add_apartment_ceiling.add_ceiling_run 으로 진짜 복도 천장·다운라이트·스프링클러를 그대로 이어 붙임, 복제 문 옆 호수 표찰 104~117호
  - 명암: 톤매핑 전 HDR(선형) 값으로 받아 /tmp/corridor_photo.png 에 HDR/K 를 sRGB 로 저장, K 는 /tmp/corridor_photo_k.txt
    → add_corridor_photo.py 의 EMISSIVE_GAIN = K × (보정값) 이면 진짜 장면과 같은 노출·톤매핑을 거쳐 명암이 이어짐
결과 확인 후 textures/corridor_photo.jpg 로 복사, K 는 add_corridor_photo.PHOTO_K 에.
"""
import asyncio, builtins
from pathlib import Path
import numpy as np
import omni.usd
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

OUT = "/tmp/corridor_photo.png"
st = omni.usd.get_context().get_stage()
st.SetEditTarget(Usd.EditTarget(st.GetSessionLayer()))
CA = "/World/Corridor_All"
STUDIO = CA + "/_PhotoStudio"
LOOKS = CA + "/Corridor/Looks"
LAM, SUEDE = LOOKS + "/Formica_Laminate_Light_6", LOOKS + "/Suede_Brown"
FE = CA + "/Obstacles/FireExtinguisher_01"
FE_KIDS = ("_2_low", "_2_low_01", "_2_low_02")       # 북(x -0.73), 남(x -2.45), 남(x -8.19)
YN, YS, H = -0.264, -3.144, 3.118                    # 복도 안쪽 면 (북 = 문1 벽, 남 = 문2 벽), 벽 높이
X0, X1 = -0.49, 24.0                                 # 사진 속 복도 x 범위 (가벽 앞면 바로 뒤부터). 40 m 는 광원이 너무 많아 Isaac 죽음(12-03)
INSET = 0.001                                        # 진짜 벽면(가벽 속 x -0.5~0.5 부분)보다 1 mm 안쪽 → 그 면이 사진에 안 비침
EYE = Gf.Vec3d(-5.0, (YN + YS) / 2, H / 2)
D = -0.5 - EYE[0]
W_PX = 1080                                          # 1440 은 광원 많을 때 12-03 Isaac 죽음
H_PX = int(round(W_PX * H / (YN - YS)))
U_K, U_0, V_K, V_0 = 1.0936, 9.3524, 1.0936, -0.0069  # 진짜 벽 UV: 북 u = K·x − U_0, 남 u = −K·x + U_0, v = K·z + V_0
DOOR_DX = (5.0, 10.0, 15.0, 20.0)
FE_NORTH_DX = (6.0, 16.0)                # 북 소화기 x ≈ 5.3, 15.3, … (북 문 2.4~3.3, 7.4~8.3 사이)
FE_SOUTH_DX = (11.05, 21.05)                  # 남 소화기 x ≈ 8.6, 18.6, … (남 문 5.6~6.6, 10.6~11.6 사이)

for _p in (STUDIO, CA + "/CorridorExtension", CA + "/CorridorPhoto"):
    if st.GetPrimAtPath(_p): st.RemovePrim(_p)
for parent in (CA + "/Doors", CA + "/Obstacles"):
    for p in st.GetPrimAtPath(parent).GetChildren():
        if p.GetName().startswith("_photo"): st.RemovePrim(p.GetPath())
inv = UsdGeom.Xformable(st.GetPrimAtPath(CA)).ComputeLocalToWorldTransform(0).GetInverse()
root = UsdGeom.Xform.Define(st, STUDIO); root.AddTransformOp().Set(inv)   # 아래는 월드 좌표


def bind(prim, mpath): UsdShade.MaterialBindingAPI.Apply(prim).Bind(UsdShade.Material(st.GetPrimAtPath(mpath)))


def quad(path, pts, uvs, mpath):
    m = UsdGeom.Mesh.Define(st, path)
    m.CreatePointsAttr([Gf.Vec3f(*p) for p in pts]); m.CreateFaceVertexCountsAttr([4]); m.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    m.CreateDoubleSidedAttr(True)
    UsdGeom.PrimvarsAPI(m).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex).Set([Gf.Vec2f(*u) for u in uvs])
    bind(m.GetPrim(), mpath)


def wall_uv(p, north): return ((U_K * p[0] - U_0) if north else (-U_K * p[0] + U_0), V_K * p[2] + V_0)


def wall(name, y, z0, z1, mpath, north, dy=0.0):
    pts = [(X0, y + dy, z0), (X1, y + dy, z0), (X1, y + dy, z1), (X0, y + dy, z1)]
    quad(f"{STUDIO}/{name}", pts, [wall_uv(p, north) for p in pts], mpath)


# 벽(라미네이트) + 걸레받이(Suede, 벽에서 6 mm 튀어나옴·높이 0.119 = 진짜 ID6140 와 같음)
wall("WallN", YN - INSET, 0.0, H, LAM, True)
wall("WallS", YS + INSET, 0.0, H, LAM, False)
for nm, y, s, north in (("N", YN, -1, True), ("S", YS, 1, False)):
    wall(f"Base{nm}_Face", y, 0.0, 0.119, SUEDE, north, dy=s * 0.006)
    top = [(X0, y, 0.119), (X1, y, 0.119), (X1, y + s * 0.006, 0.119), (X0, y + s * 0.006, 0.119)]
    quad(f"{STUDIO}/Base{nm}_Top", top, [wall_uv(p, north) for p in top], SUEDE)
quad(f"{STUDIO}/WallEnd", [(X1, YS, 0), (X1, YN, 0), (X1, YN, H), (X1, YS, H)], [(0, 0), (3.15, 0), (3.15, 3.41), (0, 3.41)], LAM)
fl = UsdGeom.Cube.Define(st, f"{STUDIO}/Floor"); fl.CreateSizeAttr(1.0)        # WhiteCorridorFloor 와 같은 높이(윗면 z 0.01)·재질
fl.AddTranslateOp().Set(Gf.Vec3d((X0 + X1) / 2, (YN + YS) / 2, 0.0)); fl.AddScaleOp().Set(Gf.Vec3f(X1 - X0, YN - YS, 0.02))
bind(fl.GetPrim(), CA + "/Looks/WhiteFloorMat")

# 문 복제 (Doors 는 회전 없음 → 월드 x 이동 그대로)
for k, dx in enumerate(DOOR_DX):
    for src in ("Door_1_North", "Door_2_South"):
        h = UsdGeom.Xform.Define(st, f"{CA}/Doors/_photo_{src}_{k}"); h.AddTranslateOp().Set(Gf.Vec3d(dx, 0, 0))
        st.DefinePrim(f"{h.GetPath()}/D").GetReferences().AddInternalReference(f"{CA}/Doors/{src}")
# 소화기 복제: FireExtinguisher_01 통째 참조(재질 포함) 후 쓸 것 하나만 남김
for side, keep, dxs in (("N", "_2_low", FE_NORTH_DX), ("S", "_2_low_01", FE_SOUTH_DX)):
    for k, dx in enumerate(dxs):
        h = UsdGeom.Xform.Define(st, f"{CA}/Obstacles/_photo_FE_{side}_{k}"); h.AddTranslateOp().Set(Gf.Vec3d(dx, 0, 0))
        d = st.DefinePrim(f"{h.GetPath()}/D"); d.GetReferences().AddInternalReference(FE)
        for kid in FE_KIDS:
            if kid != keep:
                st.OverridePrim(f"{d.GetPath()}/korean_fire_extinguisher_01/{kid}").SetActive(False)

# 천장 (add_apartment_ceiling 과 같은 높이·몰딩·다운라이트 줄·스프링클러) + 복제 문 옆 호수 표찰 (북 104·106…, 남 105·107…)
_here = Path(globals().get("__file__", "/tmp/x")).resolve().parent
_ac_py = _here / "add_apartment_ceiling.py"
if not _ac_py.exists(): _ac_py = Path("/tmp/add_apartment_ceiling.py")
AC = {"__name__": "apt_ceiling"}; exec(compile(_ac_py.read_text(encoding="utf-8"), str(_ac_py), "exec"), AC)
APT_TEX = getattr(builtins, "_apt_tex", str(_here / "textures" / "apt"))
_mats = AC["make_mats"](st, STUDIO + "/Looks")
AC["add_ceiling_run"](st, STUDIO + "/Ceil", X0, X1, _mats, AC["LIGHT_INTENSITY"])   # 광원 15개 (끝까지)
for k, dx in enumerate(DOOR_DX):
    for num, x, y, n in ((104 + 2 * k, -1.40 + dx, YN, (0, -1, 0)), (105 + 2 * k, -3.20 + dx, YS, (0, 1, 0))):
        pm = AC["_tex_mat"](st, f"{STUDIO}/Looks/Plate_{num}", f"{APT_TEX}/unit_{num}.png")
        AC["_quad"](st, f"{STUDIO}/Plate_{num}", (x, y, AC["PLATE_Z"]), n, AC["PLATE_W"], AC["PLATE_H"], pm)

pw = UsdGeom.Imageable(st.GetPrimAtPath(CA + "/PartitionWall")); pw.MakeInvisible()

cam = UsdGeom.Camera.Define(st, f"{STUDIO}/Cam")
rot = Gf.Matrix4d(0, -1, 0, 0,  0, 0, 1, 0,  -1, 0, 0, 0,  0, 0, 0, 1)   # 카메라 X → -y, Y → +z, 보는 방향(-Z) → +x
cam.AddTransformOp().Set(rot * Gf.Matrix4d().SetTranslate(EYE))
f = 10.0
cam.CreateFocalLengthAttr(f)
cam.CreateHorizontalApertureAttr(f * (YN - YS) / D); cam.CreateVerticalApertureAttr(f * H / D)
cam.CreateClippingRangeAttr(Gf.Vec2f(D + 0.005, 1000.0))


def _srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)


async def _shoot():
    import omni.replicator.core as rep
    from PIL import Image
    try:
        rp = rep.create.render_product(str(cam.GetPath()), (W_PX, H_PX))
        an = rep.AnnotatorRegistry.get_annotator("HdrColor"); an.attach(rp)
        for _ in range(4):   # 16×4 = 처음 성공한 부하. 32×6 + 주석기 2개는 12-03 Isaac 이 죽음
            await rep.orchestrator.step_async(rt_subframes=8)
        hdr = np.asarray(an.get_data(), dtype=np.float32)[..., :3]
        an.detach(); rp.destroy()
        np.save("/tmp/corridor_photo_hdr.npy", hdr)
        K = float(np.percentile(hdr, 99.7))
        Image.fromarray((_srgb(hdr / K) * 255 + 0.5).astype(np.uint8)).save(OUT)
        open("/tmp/corridor_photo_k.txt", "w").write(f"{K:.6f}")
        builtins._photo_done = f"saved {OUT} {hdr.shape} K {K:.4f} hdr mean {hdr.mean():.4f} max {hdr.max():.3f}"
    except Exception as e:
        import traceback; builtins._photo_done = "error " + traceback.format_exc()[-600:]
    finally:
        if st.GetPrimAtPath(STUDIO): st.RemovePrim(STUDIO)
        for parent in (CA + "/Doors", CA + "/Obstacles"):
            for p in st.GetPrimAtPath(parent).GetChildren():
                if p.GetName().startswith("_photo"): st.RemovePrim(p.GetPath())
        pw.MakeVisible()


builtins._photo_done = "running"
asyncio.ensure_future(_shoot())
print("shoot scheduled", W_PX, H_PX)
