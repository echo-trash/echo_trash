"""changro_map.usd: 복도 천장 + 아파트 공용복도 마감 (12-03, 사용자 요청 — 국내 브랜드 아파트 복도 느낌, 상표·로고는 넣지 않음).

넣는 것 (전부 '보이기만', 충돌체 없음 → 주행·Nav2·라이다(스캔 z 0.37 m)에 영향 없음):
  - 흰 평천장 (높이 CEIL_Z = 2.4 m, 국내 아파트 복도 반자 높이) + 벽·천장 사이 몰딩
  - 매입 다운라이트 (1.6 m 간격, 진짜 광원 DiskLight + 발광 렌즈) — 천장이 하늘 조명(Dome)을 가리므로 이걸로 복도를 밝힘.
    밝기 LIGHT_INTENSITY 는 '천장 없을 때와 바닥 밝기가 같게' Isaac 에서 HDR 로 재서 맞춤 (카메라·YOLO 가 보는 밝기 유지)
  - 스프링클러 헤드, 연기 감지기, 천장걸이 비상구 유도등
  - 호수 표찰: 문1 = 101호(북 벽), 문2 = 102호(남 벽), 문3 = 103호(서 벽) — textures/apt/unit_1xx.png
add_ceiling_run() 은 render_corridor_photo.py 가 사진 속(가벽 너머) 복도 천장을 같은 모양으로 이어 붙일 때도 씀.

좌표 (월드 m, 벽 안쪽 면): 세로 복도 x -8.46 ~ -5.294, y -3.144 ~ 3.966(엘리베이터 쪽) / 가로 복도 y -3.144 ~ -0.264, x ~ -0.5(가벽)

사용 (Isaac 없이, 맵 파일 직접 수정 — add_elevator.py 와 같은 방식. 여러 번 실행해도 결과 같음):
  d=~/isaacsim/extscache/omni.usd.libs-1.0.1+69cbf6ad.lx64.r.cp311
  PYTHONPATH=$d LD_LIBRARY_PATH=$d/bin ~/isaacsim/python.sh assets/scenes/changro_map/add_apartment_ceiling.py
  되돌리기: 같은 명령 + --remove
"""
import math
import sys
from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade

CA = "/World/Corridor_All"
ROOT = CA + "/ApartmentCeiling"
LOOKS = ROOT + "/Looks"
TEX_DIR = "./textures/apt"                 # changro_map.usd 기준 상대 경로

CEIL_Z = 2.40                              # 천장 아랫면 높이
X_W, X_E_V, X_GATE = -8.46, -5.294, -0.5   # 서 벽, 세로 복도 동 벽, 가벽 앞면
Y_S, Y_N_H, Y_N_V = -3.144, -0.264, 3.966  # 남 벽, 가로 복도 북 벽(문1), 세로 복도 북 끝(엘리베이터 쪽)
Y_ELEV = 4.03                              # 엘리베이터 2층 벽 보강판 앞면
YC_H, XC_V = (Y_S + Y_N_H) / 2, (X_W + X_E_V) / 2   # 가로·세로 복도 가운데 줄
LIGHT_STEP = 1.6
LIGHT_INTENSITY = 400000.0                 # DiskLight 밝기 — 12-03 Isaac HDR 보정: 천장 없을 때 바닥 7곳 밝기와 중앙값 일치 (흰 벽 기준, 지점별 약 ±12%)
LIGHT_RADIUS = 0.06
MOLD = 0.06                                # 몰딩 단면 (m)

LIGHTS_H = [(-4.5, YC_H), (-2.9, YC_H), (-1.3, YC_H)]                    # 가로 복도 (사진 속은 0.3, 1.9, … 로 이어짐)
LIGHTS_V = [(XC_V, YC_H), (XC_V, -0.104), (XC_V, 1.496), (XC_V, 3.096)]  # 세로 복도 (모퉁이 포함)
SPRINKLERS = [(-5.69, YC_H), (-3.7, YC_H), (-2.1, YC_H), (XC_V, -0.904), (XC_V, 0.696), (XC_V, 2.296)]
DETECTORS = [(-3.7, -1.05), (XC_V + 0.75, 2.296)]
PLATES = [  # (호수, 중심 x, y, 벽에서 복도 쪽 법선) — 문 손잡이 쪽 벽, 높이 1.55 m
    (101, -1.40, Y_N_H, (0, -1, 0)),
    (102, -3.20, Y_S, (0, 1, 0)),
    (103, X_W, -0.82, (1, 0, 0)),
]
PLATE_W, PLATE_H, PLATE_Z = 0.22, 0.10, 1.55
EXIT_SIGN = (XC_V, 0.70)                   # 세로 복도 가운데 천장걸이 (엘리베이터 쪽 화살표)

COLORS = {  # 이름: (색, 거칠기, 금속성, 발광)
    "Ceil":      ((0.93, 0.93, 0.92), 0.90, 0.0, None),
    "Mold":      ((0.88, 0.88, 0.87), 0.70, 0.0, None),
    "Trim":      ((0.95, 0.95, 0.95), 0.35, 0.2, None),
    "Lens":      ((1.00, 0.97, 0.90), 0.30, 0.0, (1.00, 0.95, 0.85)),
    "Chrome":    ((0.80, 0.80, 0.82), 0.20, 1.0, None),
    "Detector":  ((0.96, 0.96, 0.95), 0.60, 0.0, None),
    "DetLed":    ((0.10, 0.80, 0.20), 0.40, 0.0, (0.1, 0.9, 0.2)),
    "SignBody":  ((0.85, 0.86, 0.88), 0.50, 0.3, None),
}


def _w2l(st):
    """부모(Corridor_All) 변환 상쇄 행렬 → 그 아래 좌표를 월드 m 로 씀"""
    return UsdGeom.Xformable(st.GetPrimAtPath(CA)).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).GetInverse()


def _mat(st, name, looks=None):
    looks = looks or LOOKS
    color, rough, metal, emis = COLORS[name]
    m = UsdShade.Material.Define(st, f"{looks}/{name}")
    s = UsdShade.Shader.Define(st, f"{looks}/{name}/S"); s.CreateIdAttr("UsdPreviewSurface")
    s.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    s.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(rough)
    s.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metal)
    if emis:
        s.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*emis))
    m.CreateSurfaceOutput().ConnectToSource(s.ConnectableAPI(), "surface")
    return m


def _tex_mat(st, path, file, emissive=False):
    """사진 재질 (표찰·유도등). emissive=True 면 스스로 빛남 (유도등)"""
    m = UsdShade.Material.Define(st, path)
    rd = UsdShade.Shader.Define(st, path + "/st"); rd.CreateIdAttr("UsdPrimvarReader_float2")
    rd.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    tx = UsdShade.Shader.Define(st, path + "/Tex"); tx.CreateIdAttr("UsdUVTexture")
    tx.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(file)
    tx.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
    tx.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(rd.ConnectableAPI(), "result")
    tx.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
    s = UsdShade.Shader.Define(st, path + "/S"); s.CreateIdAttr("UsdPreviewSurface")
    s.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.45)
    s.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tx.ConnectableAPI(), "rgb")
    if emissive:
        s.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tx.ConnectableAPI(), "rgb")
    m.CreateSurfaceOutput().ConnectToSource(s.ConnectableAPI(), "surface")
    return m


def _bind(prim, mat): UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat)


def _box(st, path, lo, hi, mat):
    c = UsdGeom.Cube.Define(st, path); c.CreateSizeAttr(1.0); c.ClearXformOpOrder()   # 이미 있을 때 xformOp 중복 방지
    c.AddTranslateOp().Set(Gf.Vec3d(*[(a + b) / 2 for a, b in zip(lo, hi)]))
    c.AddScaleOp().Set(Gf.Vec3f(*[b - a for a, b in zip(lo, hi)]))
    _bind(c.GetPrim(), mat)


def _cyl(st, path, x, y, z0, z1, r, mat):
    c = UsdGeom.Cylinder.Define(st, path); c.CreateRadiusAttr(r); c.CreateHeightAttr(z1 - z0); c.CreateAxisAttr("Z"); c.ClearXformOpOrder()
    c.AddTranslateOp().Set(Gf.Vec3d(x, y, (z0 + z1) / 2)); _bind(c.GetPrim(), mat)


def _quad(st, path, center, normal, w, h, mat):
    """벽에 붙는 사진 판. normal = 판이 보는 방향(복도 쪽). 정면에서 보면 글자가 바로 읽힘"""
    n = Gf.Vec3d(*normal); up = Gf.Vec3d(0, 0, 1)
    right = Gf.Cross(-n, up)                    # 판을 마주 본 사람의 오른쪽
    c = Gf.Vec3d(*center) + n * 0.004           # 벽에서 4 mm 띄움
    pts = [c - right * w / 2 - up * h / 2, c + right * w / 2 - up * h / 2, c + right * w / 2 + up * h / 2, c - right * w / 2 + up * h / 2]
    m = UsdGeom.Mesh.Define(st, path)
    m.CreatePointsAttr([Gf.Vec3f(p) for p in pts]); m.CreateFaceVertexCountsAttr([4]); m.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    m.CreateNormalsAttr([Gf.Vec3f(n)] * 4); m.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    UsdGeom.PrimvarsAPI(m).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex).Set(
        [Gf.Vec2f(0, 0), Gf.Vec2f(1, 0), Gf.Vec2f(1, 1), Gf.Vec2f(0, 1)])
    _bind(m.GetPrim(), mat)


def add_downlight(st, path, x, y, mats, intensity=LIGHT_INTENSITY, light=True):
    """매입 다운라이트: 흰 테두리 + 발광 렌즈 + 진짜 광원(아래로 비춤)"""
    _cyl(st, path + "/Trim", x, y, CEIL_Z - 0.006, CEIL_Z, 0.085, mats["Trim"])
    _cyl(st, path + "/Lens", x, y, CEIL_Z - 0.008, CEIL_Z - 0.006, 0.065, mats["Lens"])
    if not light:                                              # 모양만 (먼 곳 — 사진 렌더 부하 줄임)
        return
    L = UsdLux.DiskLight.Define(st, path + "/Light")          # DiskLight 는 -Z(아래)로 빛남
    L.ClearXformOpOrder()
    L.AddTranslateOp().Set(Gf.Vec3d(x, y, CEIL_Z - 0.010))
    L.CreateRadiusAttr(LIGHT_RADIUS); L.CreateIntensityAttr(intensity)
    L.CreateColorAttr(Gf.Vec3f(1.0, 0.96, 0.90))               # 약간 따뜻한 흰색 (주거 공용부 4000 K 정도)
    # 퍼짐 제한(ShapingAPI) 없음: 12-03 원뿔 65° 로는 벽이 천장 없을 때보다 25배 어두움 → 반구 전체로 퍼지게 (벽·문 밝기 유지)


def add_sprinkler(st, path, x, y, mats):
    _cyl(st, path + "/Plate", x, y, CEIL_Z - 0.004, CEIL_Z, 0.035, mats["Chrome"])
    _cyl(st, path + "/Head", x, y, CEIL_Z - 0.030, CEIL_Z - 0.004, 0.012, mats["Chrome"])


def add_ceiling_run(st, path, x0, x1, mats, intensity=LIGHT_INTENSITY, y_s=Y_S, y_n=Y_N_H, light_until_x=1e9):
    """가로 방향(x) 복도 천장 한 구간: 천장판 + 양쪽 몰딩 + 다운라이트(1.6 m 간격, 줄은 -4.5 기준) + 스프링클러"""
    yc = (y_s + y_n) / 2
    _box(st, path + "/Slab", (x0, y_s - 0.02, CEIL_Z), (x1, y_n + 0.02, CEIL_Z + 0.05), mats["Ceil"])
    _box(st, path + "/Mold_S", (x0, y_s, CEIL_Z - MOLD), (x1, y_s + MOLD, CEIL_Z), mats["Mold"])
    _box(st, path + "/Mold_N", (x0, y_n - MOLD, CEIL_Z - MOLD), (x1, y_n, CEIL_Z), mats["Mold"])
    k0 = math.ceil((x0 + 0.3 - (-4.5)) / LIGHT_STEP)
    k = k0
    while -4.5 + k * LIGHT_STEP < x1 - 0.3:
        x = -4.5 + k * LIGHT_STEP
        add_downlight(st, f"{path}/Light_{k}", x, yc, mats, intensity, light=x < light_until_x)
        if x + LIGHT_STEP / 2 < x1 - 0.3:
            add_sprinkler(st, f"{path}/Sprinkler_{k}", x + LIGHT_STEP / 2, yc, mats)
        k += 1


def make_mats(st, looks=None):
    return {n: _mat(st, n, looks) for n in COLORS}


def add_apartment_ceiling(st: Usd.Stage, tex_dir: str = TEX_DIR, intensity: float = LIGHT_INTENSITY) -> list:
    if st.GetPrimAtPath(ROOT):
        st.RemovePrim(ROOT)
    root = UsdGeom.Xform.Define(st, ROOT); root.ClearXformOpOrder(); root.AddTransformOp().Set(_w2l(st))
    mats = make_mats(st)
    # 천장판: 세로 복도(엘리베이터 보강판까지) + 가로 복도(가벽 앞면까지)
    _box(st, ROOT + "/Slab_V", (X_W - 0.02, Y_S - 0.02, CEIL_Z), (X_E_V + 0.02, Y_ELEV, CEIL_Z + 0.05), mats["Ceil"])
    _box(st, ROOT + "/Slab_H", (X_E_V, Y_S - 0.02, CEIL_Z), (X_GATE, Y_N_H + 0.02, CEIL_Z + 0.05), mats["Ceil"])
    # 몰딩: 벽 둘레 (가벽 쪽 끝은 사진이 이어지므로 없음)
    for nm, lo, hi in (
        ("Mold_S", (X_W, Y_S, 0), (X_GATE, Y_S + MOLD, 0)),
        ("Mold_NH", (X_E_V, Y_N_H - MOLD, 0), (X_GATE, Y_N_H, 0)),
        ("Mold_EV", (X_E_V - MOLD, Y_N_H, 0), (X_E_V, Y_N_V, 0)),
        ("Mold_W", (X_W, Y_S, 0), (X_W + MOLD, Y_N_V, 0)),
        ("Mold_NV", (X_W, Y_N_V - MOLD, 0), (X_E_V, Y_N_V, 0)),
    ):
        _box(st, f"{ROOT}/{nm}", (lo[0], lo[1], CEIL_Z - MOLD), (hi[0], hi[1], CEIL_Z), mats["Mold"])
    for i, (x, y) in enumerate(LIGHTS_H + LIGHTS_V):
        add_downlight(st, f"{ROOT}/Light_{i}", x, y, mats, intensity)
    for i, (x, y) in enumerate(SPRINKLERS):
        add_sprinkler(st, f"{ROOT}/Sprinkler_{i}", x, y, mats)
    for i, (x, y) in enumerate(DETECTORS):
        _cyl(st, f"{ROOT}/Detector_{i}/Body", x, y, CEIL_Z - 0.035, CEIL_Z, 0.06, mats["Detector"])
        _cyl(st, f"{ROOT}/Detector_{i}/Led", x + 0.03, y, CEIL_Z - 0.037, CEIL_Z - 0.035, 0.006, mats["DetLed"])
    # 호수 표찰
    for num, x, y, n in PLATES:
        pm = _tex_mat(st, f"{LOOKS}/Plate_{num}", f"{tex_dir}/unit_{num}.png")
        _quad(st, f"{ROOT}/Plate_{num}", (x, y, PLATE_Z), n, PLATE_W, PLATE_H, pm)
    # 천장걸이 비상구 유도등 (양면: 남쪽에서 오는 사람·북쪽에서 오는 사람 모두 보임)
    ex, ey = EXIT_SIGN
    _box(st, ROOT + "/ExitSign/Body", (ex - 0.30, ey - 0.02, CEIL_Z - 0.30), (ex + 0.30, ey + 0.02, CEIL_Z - 0.10), mats["SignBody"])
    _box(st, ROOT + "/ExitSign/Rod", (ex - 0.005, ey - 0.005, CEIL_Z - 0.10), (ex + 0.005, ey + 0.005, CEIL_Z), mats["Chrome"])
    em = _tex_mat(st, f"{LOOKS}/ExitSign", f"{tex_dir}/exit_sign.png", emissive=True)
    for side, ny in (("S", -1), ("N", 1)):
        _quad(st, f"{ROOT}/ExitSign/Face_{side}", (ex, ey + ny * 0.02, CEIL_Z - 0.20), (0, ny, 0), 0.56, 0.18, em)
    n = sum(1 for p in Usd.PrimRange(st.GetPrimAtPath(ROOT)) if p.IsA(UsdGeom.Gprim))
    nl = sum(1 for p in Usd.PrimRange(st.GetPrimAtPath(ROOT)) if p.IsA(UsdLux.DiskLight))
    return [f"ApartmentCeiling: 천장 z {CEIL_Z} m, 형상 {n}개(충돌체 없음), 다운라이트 {nl}개 × {intensity:.0f}, 표찰 101·102·103호"]


def remove_apartment_ceiling(st: Usd.Stage) -> list:
    if st.GetPrimAtPath(ROOT):
        st.RemovePrim(ROOT)
        return ["ApartmentCeiling 삭제"]
    return []


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    out = Path(args[0]) if args else Path(__file__).resolve().parent / "changro_map.usd"
    st = Usd.Stage.Open(str(out))
    for line in (remove_apartment_ceiling if "--remove" in sys.argv else add_apartment_ceiling)(st):
        print(" -", line)
    st.GetRootLayer().Save()
    print("저장:", out)
