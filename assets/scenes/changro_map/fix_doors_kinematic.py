"""changro_map.usd 보정 (11-30) — 문 고정 + 바닥을 무한 평면으로 + 예전 장애물 + 문3 위치 조정.

1) 현관문 문짝 kinematic(고정)
   원본은 문짝(DoorLeaf)이 강체(15 kg, 경첩 + 되돌림 스프링 drive) → 문 근처에서 Arm AMR 이 혼자 밀림
   (브레이크 걸린 채 3 s 에 12~101 mm, kinematic 으로 바꾸면 0.0~0.3 mm, WORKLOG 39번). 예전 corridor_env 도 문 고정.
2) 바닥 = 무한 충돌 평면 (z 0.01, 마찰 0.5 재질) + 흰 바닥 상자 2개는 충돌만 끔 (화면엔 그대로)
   원본은 바퀴가 큰 상자(3.3 x 7.4 m, 두께 2 cm) 위에 서고 그 3.7 mm 아래에 복도 메시(ID6150)도 있음
   → 문을 고정해도 팔 초기화(관절 4.6°)만으로 차체 108 mm, ready 에서 51 mm 밀림 (마찰은 0.5 로 같음).
   예전 corridor_env(정면 파지 시연 성공)처럼 평면 바닥으로 바꾸니 팔이 움직이는 모든 단계에서 0.0~0.1 mm (WORKLOG 40번).
3) 장애물: 예전 corridor_env 의 /World/Corridor_All/Obstacles 그대로 복사 (자전거, 소화기, 택배 상자 2개 — 사용자 11-30)
   + 사용자가 GUI 로 옮긴 것은 OBSTACLE_MOVES 로 덮어씀
   텍스처 상대 경로(../../props/...)는 두 맵이 같은 깊이(assets/scenes/<맵>/)라 그대로 맞음
4) 문3(서쪽) 이 복도 남서쪽 구석에 너무 붙어 있음 (사용자 11-30) → 벽을 따라 북쪽으로 DOOR3_SHIFT_Y_M 이동
   문 전체(문틀+문짝)에 이동값을 넣고, 경첩 관절은 끔 (문이 고정이라 필요 없고, 관절 기준점은 세계 좌표라 같이 안 움직임)
   벽 구멍도 같이: 복도 벽 메시에 문 자리가 뚫려 있음 (서쪽 벽 y -2.601 ~ -1.701, 문만 옮기면 옛 구멍이 남음 — 사용자 지적)
   → 서쪽 벽(x < -8.3) 꼭짓점 중 문설주 두 줄(y -2.601, -1.701)만 +0.6 m → 남쪽 벽면이 늘어나 옛 구멍을 채우고 새 자리에 구멍
     (벽 ID6020/ID6032/ID6150 + 걸레받이 ID6090/ID6100, 인방 높이 1.829 포함. 다음 꼭짓점 y -0.089 라 겹침 없음)
   봉투·Arm 목표는 nav_spawn_bag 이 문 위치로 다시 계산하므로 따로 고칠 것 없음
사용 (Isaac 없이, 맵 파일 직접 수정):
  d=~/isaacsim/extscache/omni.usd.libs-1.0.1+69cbf6ad.lx64.r.cp311
  PYTHONPATH=$d LD_LIBRARY_PATH=$d/bin ~/isaacsim/python.sh assets/scenes/changro_map/fix_doors_kinematic.py
5) 엘리베이터 + B1 쓰레기실 붙이기 (12-01) — add_elevator.py
extract_changro_map.py 도 저장 전에 fix_doors() 를 부름 (다시 뽑아도 유지).
"""
import sys
from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

DOORS_ROOT = "/World/Corridor_All/Doors"
FLOOR_BOXES = ["/World/Corridor_All/WhiteCorridorFloor/Floor_VerticalArm", "/World/Corridor_All/WhiteCorridorFloor/Floor_HorizontalArm"]
PLANE_PATH = "/World/FloorPlane/CollisionPlane"
PLANE_Z = 0.01                                   # 흰 바닥 윗면과 같은 높이 (로봇 스폰 높이 그대로)
FLOOR_MATERIAL = "/World/Physics_Materials/physics_material"   # 정지 0.5 / 운동 0.5 (corridor_env 와 같음)
OBSTACLES = "/World/Corridor_All/Obstacles"
OBSTACLES_SRC = Path(__file__).resolve().parent.parent / "corridor_env" / "corridor_env.usd"
DOOR3 = "/World/Corridor_All/Doors/Door_3_West"
DOOR3_SHIFT_Y_M = 0.6                            # 북쪽(+y)으로 (원래 중심 y -2.155 → -1.555)
# 사용자가 GUI 로 옮긴 장애물 (11-30). 값 = 부모 기준 xformOp:translate (복사 뒤 덮어씀)
OBSTACLE_MOVES = {
    "FireExtinguisher_01/korean_fire_extinguisher_01/_2_low_01": (2.315022366004354, -1.7198116326414596, 0.0),  # 가운데 소화기: 월드 x -2.96 → -2.39
}
WALL_MESH_ROOT = "/World/Corridor_All/Corridor"
WEST_WALL_X_MAX = -8.3                           # 서쪽 벽 꼭짓점 (안쪽 면 x -8.46, 바깥 -8.552)
DOOR3_JAMBS_Y = (-2.601, -1.701)                 # 원래 문설주 y (벽 구멍 남/북 경계)


def fix_doors(layer: Sdf.Layer) -> list:
    """layer 에 문 고정 + 평면 바닥 적용. 바꾼 경로 목록 반환"""
    st = Usd.Stage.Open(layer)
    done = []
    root = st.GetPrimAtPath(DOORS_ROOT)
    for door in (root.GetChildren() if root else []):
        leaf = st.GetPrimAtPath(f"{door.GetPath()}/HingeBase/DoorLeaf")
        if leaf and leaf.HasAPI(UsdPhysics.RigidBodyAPI):
            UsdPhysics.RigidBodyAPI(leaf).CreateKinematicEnabledAttr(True)
            done.append(str(leaf.GetPath()))
            print("문 고정(kinematic):", leaf.GetPath())
    # 평면 바닥: 충돌 전용(guide = 렌더 안 됨)
    UsdGeom.Xform.Define(st, str(Sdf.Path(PLANE_PATH).GetParentPath()))
    pl = UsdGeom.Plane.Define(st, PLANE_PATH)
    pl.CreateAxisAttr("Z"); pl.CreateWidthAttr(100.0); pl.CreateLengthAttr(100.0); pl.CreatePurposeAttr("guide")
    UsdGeom.XformCommonAPI(pl.GetPrim()).SetTranslate(Gf.Vec3d(0.0, 0.0, PLANE_Z))
    UsdPhysics.CollisionAPI.Apply(pl.GetPrim())
    mat = st.GetPrimAtPath(FLOOR_MATERIAL)
    if mat:
        UsdShade.MaterialBindingAPI.Apply(pl.GetPrim()).Bind(UsdShade.Material(mat), UsdShade.Tokens.weakerThanDescendants, "physics")
    done.append(PLANE_PATH)
    print(f"평면 바닥: {PLANE_PATH} (z {PLANE_Z}, 재질 {FLOOR_MATERIAL if mat else '없음'})")
    for f in FLOOR_BOXES:
        p = st.GetPrimAtPath(f)
        if p and p.HasAPI(UsdPhysics.CollisionAPI):
            UsdPhysics.CollisionAPI(p).CreateCollisionEnabledAttr(False)
            done.append(f)
            print("흰 바닥 상자 충돌 끔:", f)
    done += add_obstacles(layer) + move_door3(st)
    # 5) 엘리베이터 + B1 쓰레기실 (12-01, 팀원 second_floor 에서) + 평면 ↔ 평면 아래 강체 충돌 예외 → add_elevator.py
    from add_elevator import add_elevator   # noqa: E402 (같은 폴더)
    done += add_elevator(layer)
    return done


def add_obstacles(layer: Sdf.Layer) -> list:
    """corridor_env 의 장애물을 그대로 복사 (이미 내용이 있으면 덮어씀)"""
    src = Sdf.Layer.FindOrOpen(str(OBSTACLES_SRC))
    if not src or not src.GetPrimAtPath(OBSTACLES):
        print("장애물 원본 없음:", OBSTACLES_SRC)
        return []
    Sdf.CreatePrimInLayer(layer, OBSTACLES)
    Sdf.CopySpec(src, OBSTACLES, layer, OBSTACLES)
    names = [c.name for c in layer.GetPrimAtPath(OBSTACLES).nameChildren]
    print("장애물 복사 (corridor_env):", names)
    st = Usd.Stage.Open(layer)
    for rel, t in OBSTACLE_MOVES.items():
        q = st.GetPrimAtPath(f"{OBSTACLES}/{rel}")
        if q:
            q.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*t))
            print("장애물 위치 (사용자 배치):", rel, t)
    return [OBSTACLES]


def move_door3(st: Usd.Stage) -> list:
    """문3 전체를 북쪽으로 DOOR3_SHIFT_Y_M (여러 번 실행해도 한 번만 적용되게 translate 값을 '설정')"""
    door = st.GetPrimAtPath(DOOR3)
    if not door:
        return []
    UsdGeom.XformCommonAPI(door).SetTranslate(Gf.Vec3d(0.0, DOOR3_SHIFT_Y_M, 0.0))
    j = st.GetPrimAtPath(f"{DOOR3}/HingeJoint")
    if j:
        UsdPhysics.Joint(j).CreateJointEnabledAttr(False)
    print(f"문3 이동: 북쪽 {DOOR3_SHIFT_Y_M} m, 경첩 관절 끔")
    return [DOOR3] + move_door3_opening(st)


def move_door3_opening(st: Usd.Stage) -> list:
    """벽 메시의 문3 구멍을 문과 같이 옮김. 원래 문설주 꼭짓점이 있을 때만 (두 번 실행해도 한 번만)"""
    import numpy as np
    done = []
    for p in Usd.PrimRange(st.GetPrimAtPath(WALL_MESH_ROOT)):
        if not p.IsA(UsdGeom.Mesh):
            continue
        mesh = UsdGeom.Mesh(p)
        P = np.array(mesh.GetPointsAttr().Get(), dtype=float)
        if len(P) == 0:
            continue
        M = np.array(UsdGeom.Xformable(p).ComputeLocalToWorldTransform(Usd.TimeCode.Default()), dtype=float)   # 행벡터 규약
        W = (np.c_[P, np.ones(len(P))] @ M)[:, :3]
        sel = (W[:, 0] < WEST_WALL_X_MAX) & np.any([np.abs(W[:, 1] - y) < 0.002 for y in DOOR3_JAMBS_Y], axis=0)
        if not sel.any():
            continue
        W[sel, 1] += DOOR3_SHIFT_Y_M
        L = (np.c_[W, np.ones(len(W))] @ np.linalg.inv(M))[:, :3]
        mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(L.astype(np.float32)))
        ext = UsdGeom.Boundable.ComputeExtentFromPlugins(mesh, Usd.TimeCode.Default())
        if ext:
            mesh.GetExtentAttr().Set(ext)
        done.append(str(p.GetPath()))
        print(f"벽 구멍 이동: {p.GetName()} 꼭짓점 {int(sel.sum())}개 y +{DOOR3_SHIFT_Y_M}")
    if not done:
        print("벽 구멍: 원래 문설주 꼭짓점 없음 (이미 옮겼음)")
    return done


if __name__ == "__main__":
    out = Path(__file__).resolve().parent / "changro_map.usd"
    lay = Sdf.Layer.FindOrOpen(str(out))
    if not fix_doors(lay):
        sys.exit("바꾼 것 없음")
    lay.Save()
    print("저장:", out)
