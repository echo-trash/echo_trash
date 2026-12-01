"""changro_map.usd 에 엘리베이터 + B1 쓰레기실 붙이기 (12-01, 사용자 요청 — 팀원 changro_pjt 브랜치에서 가져옴).

가져오는 곳: second_floor/corridor_env.usd (팀원 원본 그대로, git checkout origin/changro_pjt -- second_floor/)
  - /World/Corridor_All/ElevatorSystem       카(250 kg 강체 + 수직 관절), 위·아래층 미닫이 문 4개, 호출 버튼 2개, 2층 벽 보강판
  - /World/Corridor_All/TrashCollectionFloor B1(z -3.3) 바닥·벽·쓰레기통 3개·배출 구역·조명
  - /World/Corridor_All/Looks/<재질 17개>     위 두 묶음이 쓰는 색 재질 (텍스처 없음)
  두 맵의 복도 좌표가 같아서 경로·좌표 그대로 복사 (12-01 확인: 복도 메시는 우리 문3 이동·장애물만 다름).

⚠ 엘리베이터 문 앞 벽 (12-01 사용자: "문 앞에 벽을 치워야"):
  우리 복도 메시에는 원래 '그림 엘리베이터'(닫힌 문짝 메시 + 그 뒤 벽면 y 3.966)가 충돌체로 남아 있어 진짜 문이 열려도 막힘.
  팀원 corridor_env 는 이것들을 지웠음 → 같은 것을 여기서 제거 (문짝 4개 비활성, 벽 메시 ID6032(앞 y 3.966)·ID6150(뒤 y 4.092)
  에서 엘리베이터 쪽 면만 삭제 — 팀원 원본과 같은 면 수 6·4개). 빈 자리는 엘리베이터 2층 벽 보강판(UpperWallPatch)이 막음.
  ID6032 는 우리 문3 이동으로 팀원 것과 달라 통째로 복사하지 않고 해당 면만 지움.

⚠ 바닥 처리 (A안, 사용자 결정 12-01):
  우리 맵 바닥은 무한 충돌 평면(z 0.01, fix_doors_kinematic 2번 — 차체 밀림 0.0 mm). PhysX 평면은 크기 설정과 무관하게
  '그 높이 아래 전부 땅'(12-01 확인: 9 x 7 m 로 줄여도 80 m 밖에서 맞음) → 평면 아래 강체(카·아래층 문·B1 버튼)를 위로 밀어냄.
  → 평면 ↔ 그 강체들만 충돌 예외(FilteredPairs). 로봇이 카에 타고 내려갈 때는 미션이 평면 충돌을 껐다가 2층 도착 후 켬
    (ELEVATOR_PLANE_TOGGLE 참고, 미션 연결 단계에서 구현).

사용 (Isaac 없이, 맵 파일 직접 수정 — fix_doors_kinematic 이 마지막에 이 함수를 부름):
  d=~/isaacsim/extscache/omni.usd.libs-1.0.1+69cbf6ad.lx64.r.cp311
  PYTHONPATH=$d LD_LIBRARY_PATH=$d/bin ~/isaacsim/python.sh assets/scenes/changro_map/add_elevator.py
"""
import sys
from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

ROOT = Path(__file__).resolve().parents[3]           # 저장소 루트 (절대경로 하드코딩 없이)
SRC_USD = ROOT / "second_floor" / "corridor_env.usd"
COPY_PRIMS = ("/World/Corridor_All/ElevatorSystem", "/World/Corridor_All/TrashCollectionFloor")
LOOKS = "/World/Corridor_All/Looks"
PLANE_PATH = "/World/FloorPlane/CollisionPlane"       # fix_doors_kinematic.PLANE_PATH 와 같음
# 평면(z 0.01) 아래에 있는 강체 → 평면과 충돌 예외 (아니면 Play 순간 위로 튀어 오름)
#   카: 평소 B1(z -3.38 ~ -1.02)에 있고 2층에 올라와도 카 바닥 윗면이 평면 높이 근처
#   아래층 문·버튼: z -3.29 ~ -1.23
CORRIDOR = "/World/Corridor_All/Corridor/node_ColladaAutoName__0"
OLD_ELEV_DOORS = (   # 복도 메시 속 닫힌 엘리베이터 문짝 (팀원 원본에 없음)
    CORRIDOR + "/ID287/ID288/ID348/ID349/ID361/ID362/ID363/ID364/ID365",
    CORRIDOR + "/ID287/ID288/ID348/ID349/ID361/ID362/ID363/ID364/ID375",
    CORRIDOR + "/ID287/ID288/ID348/ID349/ID361/ID362/ID385/ID386/ID387",
    CORRIDOR + "/ID287/ID288/ID348/ID349/ID361/ID362/ID385/ID386/ID397",
)
# (벽 메시, 상자): 꼭짓점이 전부 상자 안인 면 삭제 (월드 m). 엘리베이터 2층 벽 보강판(y 4.03~4.09, 문 구멍만 뚫림)이 대신 막음
HOLE_WALLS = (
    (CORRIDOR + "/ID6032", ((-6.63, 3.95, -0.05), (-5.28, 3.98, 3.20))),   # 복도 쪽 벽면
    (CORRIDOR + "/ID6150", ((-8.47, 4.08, -0.05), (-5.28, 4.10, 3.20))),   # 벽 뒷면 (보강판 뒤)
)
# 2층 오른쪽 문짝은 열릴 때 x -5.517 → -5.082 로 미끄러지는데 복도 동쪽 벽 끝(x -5.294 ~ -5.224)에 걸려
#   반(0.22 m)만 열림 → 문 구멍이 0.68 m 로 줄어 Tray(0.80 m)가 못 들어감 (12-01 사용자 화면: '문 앞 벽'). 문짝 ↔ 그 벽 충돌 예외
DOOR_WALL_FILTER = {
    # 문짝이 지나가는 길의 면: 벽 끝면 x -5.294 (ID6032 벽, ID6080 걸레받이 — 실제로 여기서 멈춤), 벽 바깥면 x -5.224 (ID6020)
    "/World/Corridor_All/ElevatorSystem/Door_upper_R": (CORRIDOR + "/ID6032", CORRIDOR + "/ID6080", CORRIDOR + "/ID6020"),
}
BELOW_PLANE_BODIES = (
    "/World/Corridor_All/ElevatorSystem/Car",
    "/World/Corridor_All/ElevatorSystem/Door_lower_L",
    "/World/Corridor_All/ElevatorSystem/Door_lower_R",
    "/World/Corridor_All/ElevatorSystem/Button_lower_call/ButtonCap",
)


def _materials_used(src_layer: Sdf.Layer) -> list:
    """복사할 묶음이 쓰는 Looks 재질 이름"""
    st = Usd.Stage.Open(src_layer)
    names = set()
    for r in COPY_PRIMS:
        for p in Usd.PrimRange(st.GetPrimAtPath(r)):
            for rel in p.GetRelationships():
                for t in rel.GetTargets():
                    if str(t).startswith(LOOKS + "/"):
                        names.add(str(t)[len(LOOKS) + 1:].split("/")[0])
    return sorted(names)


def _copy(src: Sdf.Layer, dst: Sdf.Layer, path: str):
    """src 의 path 를 dst 같은 경로로 (있으면 지우고 다시 → 여러 번 실행해도 같음)"""
    parent = dst.GetPrimAtPath(str(Sdf.Path(path).GetParentPath()))
    name = Sdf.Path(path).name
    if name in parent.nameChildren:
        del parent.nameChildren[name]
    if not Sdf.CopySpec(src, path, dst, path):
        raise RuntimeError(f"복사 실패: {path}")


def _drop_faces(mesh: UsdGeom.Mesh, drop: set):
    """메시에서 면 번호 drop 제거 (면별·꼭짓점별 primvar, GeomSubset 번호까지 맞춤)"""
    counts = list(mesh.GetFaceVertexCountsAttr().Get())
    idx = list(mesh.GetFaceVertexIndicesAttr().Get())
    keep_fv, new_counts, new_idx, k = [], [], [], 0
    for fi, c in enumerate(counts):
        if fi not in drop:
            new_counts.append(c)
            new_idx += idx[k:k + c]
            keep_fv += range(k, k + c)
        k += c
    keep_f = [fi for fi in range(len(counts)) if fi not in drop]
    remap = {old: new for new, old in enumerate(keep_f)}
    for pv in UsdGeom.PrimvarsAPI(mesh).GetPrimvars() + [UsdGeom.Primvar(mesh.GetNormalsAttr())]:
        interp = mesh.GetNormalsInterpolation() if pv.GetName() == "normals" else pv.GetInterpolation()
        keep = keep_fv if interp == UsdGeom.Tokens.faceVarying else keep_f if interp == UsdGeom.Tokens.uniform else None
        if keep is None:
            continue
        tgt = pv.GetIndicesAttr() if pv.IsIndexed() else pv.GetAttr()
        vals = tgt.Get()
        if vals is not None and len(vals) == (len(idx) if interp == UsdGeom.Tokens.faceVarying else len(counts)):
            tgt.Set(type(vals)([vals[i] for i in keep]))
    for sub in UsdGeom.Subset.GetAllGeomSubsets(mesh):
        ia = sub.GetIndicesAttr()
        ia.Set([remap[i] for i in ia.Get() if i in remap])
    mesh.GetFaceVertexCountsAttr().Set(new_counts)
    mesh.GetFaceVertexIndicesAttr().Set(new_idx)


def open_elevator_hole(st: Usd.Stage) -> list:
    """복도 메시 속 옛 엘리베이터 문짝·앞 벽면 제거 (여러 번 실행해도 같음)"""
    done = []
    for d in OLD_ELEV_DOORS:
        pr = st.GetPrimAtPath(d)
        if pr and pr.IsActive():
            pr.SetActive(False)
            done.append(d + " (비활성)")
    for wall, (lo, hi) in HOLE_WALLS:
        pr = st.GetPrimAtPath(wall)
        if not pr:
            continue
        mesh = UsdGeom.Mesh(pr)
        M = UsdGeom.Xformable(pr).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        P = [M.Transform(Gf.Vec3d(v)) for v in mesh.GetPointsAttr().Get()]
        inside = [all(lo[i] <= v[i] <= hi[i] for i in range(3)) for v in P]
        idx, drop, k = list(mesh.GetFaceVertexIndicesAttr().Get()), set(), 0
        for fi, c in enumerate(mesh.GetFaceVertexCountsAttr().Get()):
            if all(inside[j] for j in idx[k:k + c]):
                drop.add(fi)
            k += c
        if drop:
            _drop_faces(mesh, drop)
            done.append(f"{wall.split('/')[-1]} (엘리베이터 쪽 벽면 {len(drop)}개 삭제)")
    print("엘리베이터 문 구멍:", done or "이미 뚫려 있음")
    return done


def add_elevator(layer: Sdf.Layer) -> list:
    """layer(changro_map) 에 엘리베이터·B1 쓰레기실·재질 복사 + 평면 충돌 예외. 바꾼 경로 목록 반환"""
    if not SRC_USD.is_file():
        print(f"엘리베이터 원본 없음: {SRC_USD} (git checkout origin/changro_pjt -- second_floor/) → 건너뜀")
        return []
    src = Sdf.Layer.FindOrOpen(str(SRC_USD))
    done = []
    for p in COPY_PRIMS:
        _copy(src, layer, p)
        done.append(p)
        print("복사:", p)
    mats = _materials_used(src)
    for m in mats:
        _copy(src, layer, f"{LOOKS}/{m}")
    done.append(f"{LOOKS}/(재질 {len(mats)}개)")
    print(f"재질 {len(mats)}개 복사: {mats}")

    st = Usd.Stage.Open(layer)
    done += open_elevator_hole(st)
    for door, walls in DOOR_WALL_FILTER.items():
        dp = st.GetPrimAtPath(door)
        if dp:
            UsdPhysics.FilteredPairsAPI.Apply(dp).CreateFilteredPairsRel().SetTargets([Sdf.Path(w) for w in walls])
            done.append(f"{door} ↔ {walls} (FilteredPairs)")
            print("문짝 ↔ 벽 충돌 예외:", door.split("/")[-1], [w.split("/")[-1] for w in walls])
    pl = st.GetPrimAtPath(PLANE_PATH)
    if not pl:
        print(f"평면 {PLANE_PATH} 없음 → 충돌 예외 생략 (fix_doors 먼저)")
        return done
    rel = UsdPhysics.FilteredPairsAPI.Apply(pl).CreateFilteredPairsRel()
    targets = [Sdf.Path(b) for b in BELOW_PLANE_BODIES if st.GetPrimAtPath(b)]
    rel.SetTargets(targets)
    done.append(PLANE_PATH + " (FilteredPairs)")
    print(f"평면 ↔ 충돌 예외 {len(targets)}개: {[str(t).split('/')[-1] if 'ButtonCap' not in str(t) else 'Button_lower_call' for t in targets]}")
    return done


if __name__ == "__main__":
    out = Path(__file__).resolve().parent / "changro_map.usd"
    lay = Sdf.Layer.FindOrOpen(str(out))
    if not add_elevator(lay):
        sys.exit("바꾼 것 없음")
    lay.Save()
    print("저장:", out)
