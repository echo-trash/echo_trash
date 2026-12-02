# 1단계: 복도 씬 열기 + Tray AMR / Arm AMR(M1013A + 2FGP20 + 손목 D455) 배치 (세션 레이어, 원본 수정 없음)
import builtins, carb, omni.usd, omni.timeline
import os
from pathlib import Path
def _repo_root():
    # 저장소 루트: ECHO_TRASH_ROOT 환경변수 > __file__/cwd 상위 탐색 > 기본 홈 경로
    if os.environ.get("ECHO_TRASH_ROOT"):
        return Path(os.environ["ECHO_TRASH_ROOT"]).resolve()
    candidates = []
    f = globals().get("__file__")
    if f:
        p = Path(f).resolve()
        candidates.extend([p] + list(p.parents))
    candidates.extend([Path.cwd()] + list(Path.cwd().parents))
    candidates.extend([Path.home() / "workspace" / "echo_trash", Path.home() / "echo_trash"])
    for cand in candidates:
        if (cand / "AGENTS.md").is_file() and (cand / "assets" / "robot").is_dir():
            return cand
    raise RuntimeError("ECHO_TRASH_ROOT 환경변수를 저장소 루트로 지정하세요")
ROOT = _repo_root()
from pxr import Usd, UsdGeom, UsdLux, Gf, PhysxSchema
carb.settings.get_settings().set("/app/omni.graph.scriptnode/opt_in", True)
tl = omni.timeline.get_timeline_interface(); tl.stop()
for k in ("_pick_sub", "_avoid_sub", "_fold_sub", "_drive_sub", "_m1013_sub"):
    s = getattr(builtins, k, None)
    if s is not None: s.unsubscribe(); setattr(builtins, k, None)
for k in ("_depth_rp", "_depth_annot"): setattr(builtins, k, None)
# changro 점군 파지(closed_loop_grasp)의 손목 카메라 연결 캐시 (12-01): 장면을 새로 열면 렌더 출력이 사라지는데 _clg 가 남아 있으면
#   pc_pick 이 그걸 재사용 → 'Annotator rgb is not attached to any render products' 로 문 3 부터 파지 실패 → 새 장면마다 지움
if getattr(builtins, "_clg", None) is not None:
    try:
        for _k in ("rgb_w", "dep_w"):
            _a = builtins._clg.get(_k)
            if _a is not None: _a.detach()
    except Exception: pass
    builtins._clg = None
# 재배치 데모(pick_with_reposition.py)가 남긴 Play 구독 해제 (11-30): 안 지우면 씬을 새로 열어도 Play 때 파지 데모가 다시 돌면서
# LITE_DEMO 로 라이다 그래프를 꺼 버림 → /arm_robot/scan 이 안 나와 Nav2 AMCL 초기 위치가 안 잡힘
# _elev_robot_sub = elevator_robot.py (12-01): 예전 장면 stage 를 잡고 매 프레임 에러 → 새 장면 열기 전에 해제
for k in ("_repos_tl_sub", "_repos_upd_sub", "_repos_drive_sub", "_ap_tl_sub", "_ap_upd_sub", "_nav_reset_sub", "_nav_reset_upd", "_look_sub", "_elev_robot_sub"):   # _ap_* = autoplay(run_all) 구독
    s = getattr(builtins, k, None)
    if s is not None: s.unsubscribe(); setattr(builtins, k, None)
if getattr(builtins, "_repos_node", None) is not None:
    try: builtins._repos_node.destroy_node()
    except Exception: pass
    builtins._repos_node = None
builtins._reposition_mode = False   # _keep_arm_drive 는 pick_with_reposition 이 run_all 전에 켜므로 여기서 건드리지 않음
builtins._repos_visited = []
builtins._arm_home_q = None   # nav_pick_bag 초기화 자세 캐시 (새 씬마다 다시 읽음)
# Nav2 봉투 시나리오(nav_pick_bag.py) 옵션 초기화 → 다른 데모에 안 넘어가게
builtins._carry_toward_bag = False
if hasattr(builtins, "_lite_demo"): del builtins._lite_demo
# 맵 선택: builtins._scene_map (GUI 에서 지정) > 환경변수 ECHO_SCENE > 기본 changro (11-30 변경)
#   changro  = changro_pjt 의 changro_world 에서 맵만 추출 (복도 + 흰 바닥 + 현관문 3개, 좌표는 corridor_env 와 동일)
#   corridor = 예전 복도 맵 (문 없음, 기존 Nav2 지도 corridor.pgm 을 만든 맵)
_SCENES = {"changro": "assets/scenes/changro_map/changro_map.usd", "corridor": "assets/scenes/corridor_env/corridor_env.usd"}
builtins._scene_map = getattr(builtins, "_scene_map", None) or os.environ.get("ECHO_SCENE", "changro")
print("scene map:", builtins._scene_map, _SCENES[builtins._scene_map])
ctx = omni.usd.get_context(); ctx.open_stage(str(ROOT / _SCENES[builtins._scene_map]))
st = ctx.get_stage(); st.SetEditTarget(Usd.EditTarget(st.GetSessionLayer()))
PhysxSchema.PhysxSceneAPI.Apply(st.GetPrimAtPath("/physicsScene")).CreateTimeStepsPerSecondAttr(120)
UsdLux.DomeLight.Define(st, "/World/TestDome").CreateIntensityAttr(800)
# 시작 위치 = 시나리오대로 엘리베이터 앞 (각 로봇 config 의 SPAWN_ELEVATOR: x, y, yaw_deg)
import importlib.util
def _cfg(rel):
    spec = importlib.util.spec_from_file_location("_cfg_" + Path(rel).stem, ROOT / rel); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
_tray_sp = _cfg("assets/robot/tray_amr/tray_config.py").SPAWN_ELEVATOR
_arm_sp = _cfg("assets/robot/mobile_manipulator/mm_config.py").SPAWN_ELEVATOR
# 지도 작성 때는 builtins._with_tray = False → Arm AMR 만 (Tray 가 라이다에 찍혀 지도에 박히는 것 방지)
WITH_TRAY = getattr(builtins, "_with_tray", True)
ROBOTS = [("/World/tray_amr", "tray_amr/tray_amr.usd", _tray_sp[:2], _tray_sp[2])] if WITH_TRAY else []
WITH_ARM = getattr(builtins, "_with_arm", True)     # False = Tray 만 (Tray 단독 주행 시험용)
if WITH_ARM:
    # 팔 선택: builtins._arm_variant (GUI 에서 지정) > 환경변수 ECHO_ARM > 기본 m0609c (11-28 변경)
    #   m0609c = M0609 + 2FGP20 곡면 핑거 (ECHO_ARM=m0609c 로 빌드한 mobile_manipulator_m0609c.usd)
    _ARM_USD = {"m1013a": ("mobile_manipulator.usd", "m1013_2fgp20"), "m0609c": ("mobile_manipulator_m0609c.usd", "m0609_2fgp20")}
    builtins._arm_variant = getattr(builtins, "_arm_variant", None) or os.environ.get("ECHO_ARM", "m0609c")
    _usd, _prim = _ARM_USD[builtins._arm_variant]
    builtins._arm_prim = f"/World/arm_amr/{_prim}"     # pick_place_bags.py 가 이 경로로 팔을 찾음
    print("arm variant:", builtins._arm_variant, _usd)
    ROBOTS.append(("/World/arm_amr", f"mobile_manipulator/{_usd}", _arm_sp[:2], _arm_sp[2]))
for path, usd, xy, yaw in ROBOTS:
    r = st.DefinePrim(path, "Xform"); r.GetReferences().AddReference(str(ROOT / "assets/robot" / usd))
    xf = UsdGeom.Xformable(r); xf.ClearXformOpOrder(); xf.AddTranslateOp().Set(Gf.Vec3d(xy[0], xy[1], 0.0)); xf.AddRotateZOp().Set(yaw)
# 팔·그리퍼 강체 전부 접촉 보고 켬 (12-01, 사용자 승인): pick_guard 가 '팔이 벽·문을 누르면 즉시 정지' 를 하려면 필요.
#   예전엔 손가락 2개만 켜져 있고 그리퍼 몸통(Housing)·팔 링크는 꺼져 있었음 → 몸통이 벽을 눌러도 아무도 몰랐음 (문 3 차체 28° 돌아감).
#   모양·질량·관절은 그대로, '닿으면 힘을 알려라' 표시만. Play 전에 붙여야 반영됨 (세션 레이어라 USD 파일은 안 바뀜)
if WITH_ARM:
    from pxr import UsdPhysics
    _n_cr = 0
    for _p in Usd.PrimRange(st.GetPrimAtPath(builtins._arm_prim)):
        if _p.HasAPI(UsdPhysics.RigidBodyAPI):
            PhysxSchema.PhysxContactReportAPI.Apply(_p).CreateThresholdAttr(0.0)
            _n_cr += 1
    print(f"팔·그리퍼 접촉 보고 켬: 강체 {_n_cr}개")
# B1 배출 = 덤프트럭 방식 (12-01 사용자 C안): 팔로는 바구니 봉투를 못 집음 (팔이 안 닿고 손가락 틈 없음)
#   ① Tray 바구니 고정 관절(basket_joint)을 '뒤쪽 아래 모서리 경첩'으로 바꿈 → elevator_robot.TrayDump 가 앞을 들어 쏟음
#      (관절 구조는 Play 전에만 바꿀 수 있어 여기서. 무게 센서는 받침판 아래 load_cell_joint 라 영향 없음)
#   ② B1 쓰레기통 3개 모두 '내리는 쪽(서쪽) 벽'만 낮춤 (경첩 높이 0.47 m 보다 낮아야 봉투가 넘어감). 나머지 3면은 파란 통처럼
#      0.72 m 그대로 = 깊이 유지 (12-01 사용자: 내리는 곳만 낮으면 됨). 세 통 모양 통일. 세션 레이어라 맵 파일은 그대로
TILT_HINGE_LOCAL = (-0.355, 0.0, 0.0)     # 바구니 좌표: 뒤 벽(x -0.345) 바깥 아래 모서리
TILT_STIFFNESS = 1000.0                    # N·m/deg (봉투 15 kg + 바구니 3 kg 을 0.1° 안으로 붙잡음)
TILT_DAMPING = 100.0
TILT_LIMIT_DEG = (-70.0, 1.0)              # 음수 = 앞이 들림
BIN_WALL_H = {"Wall_W": 0.30, "Wall_E": 0.72, "Wall_N": 0.72, "Wall_S": 0.72}   # 서쪽 = Tray 가 붙는 쪽만 낮게
BINS = ("Bin_General", "Bin_Recycle", "Bin_Extra")
B1_FLOOR_Z = -3.30
def _prepare_tray_dump(st):
    from pxr import UsdPhysics
    fixed = st.GetPrimAtPath("/World/tray_amr/joints/basket_joint")
    if fixed and fixed.IsActive():
        fixed.SetActive(False)
        j = UsdPhysics.RevoluteJoint.Define(st, "/World/tray_amr/joints/basket_tilt_joint")
        j.CreateBody0Rel().SetTargets(["/World/tray_amr/weight_sensor/sensor_platter"])
        j.CreateBody1Rel().SetTargets(["/World/tray_amr/trash_basket"])
        hx, hy, hz = TILT_HINGE_LOCAL
        j.CreateLocalPos0Attr(Gf.Vec3f(hx, hy, hz + 0.008)); j.CreateLocalRot0Attr(Gf.Quatf(1, 0, 0, 0))   # 받침판 = 바구니보다 8 mm 아래 (예전 고정 관절과 같음)
        j.CreateLocalPos1Attr(Gf.Vec3f(hx, hy, hz)); j.CreateLocalRot1Attr(Gf.Quatf(1, 0, 0, 0))
        j.CreateAxisAttr("Y")
        j.CreateLowerLimitAttr(TILT_LIMIT_DEG[0]); j.CreateUpperLimitAttr(TILT_LIMIT_DEG[1])
        d = UsdPhysics.DriveAPI.Apply(j.GetPrim(), "angular")
        d.CreateTypeAttr("force"); d.CreateStiffnessAttr(TILT_STIFFNESS); d.CreateDampingAttr(TILT_DAMPING)
        d.CreateMaxForceAttr(1e6); d.CreateTargetPositionAttr(0.0)
        print("Tray 바구니 경첩 관절 추가 (basket_tilt_joint, 뒤 아래 모서리, Y축)")
    for bn in BINS:
        b = f"/World/Corridor_All/TrashCollectionFloor/{bn}"
        for w, h in BIN_WALL_H.items():
            pr = st.GetPrimAtPath(f"{b}/{w}")
            if not pr:
                continue
            sc, tr = pr.GetAttribute("xformOp:scale"), pr.GetAttribute("xformOp:translate")
            v, t = sc.Get(), tr.Get()
            sc.Set(Gf.Vec3f(v[0], v[1], h)); tr.Set(Gf.Vec3d(t[0], t[1], B1_FLOOR_Z + h / 2))
    if st.GetPrimAtPath("/World/Corridor_All/TrashCollectionFloor/Bin_General"):
        print(f"B1 쓰레기통 {len(BINS)}개 서쪽(내리는 쪽) 벽만 낮춤 {BIN_WALL_H}")
if WITH_TRAY:
    _prepare_tray_dump(st)
# /clock 은 Arm AMR USD 만 발행 (두 대 같이 띄울 때 중복 방지, tray_config.PUBLISH_CLOCK = False)
#  → Arm 없이 Tray 만 띄우면 /clock 이 없어 Nav2(use_sim_time) 가 시작을 못 함 (11-28) → 씬에 시계 그래프 추가
if not WITH_ARM and not st.GetPrimAtPath("/World/ClockGraph"):
    import omni.graph.core as og
    og.Controller.edit({"graph_path": "/World/ClockGraph", "evaluator_name": "execution"}, {
        og.Controller.Keys.CREATE_NODES: [("Tick", "omni.graph.action.OnPlaybackTick"), ("Ctx", "isaacsim.ros2.bridge.ROS2Context"),
                                          ("Time", "isaacsim.core.nodes.IsaacReadSimulationTime"), ("Pub", "isaacsim.ros2.bridge.ROS2PublishClock")],
        og.Controller.Keys.CONNECT: [("Tick.outputs:tick", "Pub.inputs:execIn"), ("Ctx.outputs:context", "Pub.inputs:context"),
                                     ("Time.outputs:simulationTime", "Pub.inputs:timeStamp")],
        og.Controller.Keys.SET_VALUES: [("Pub.inputs:topicName", "/clock")]})
    print("Tray 단독 → /clock 그래프 추가")
from isaacsim.core.utils.viewports import set_camera_view
set_camera_view(eye=[-5.6, 1.0, 2.2], target=[-7.5, 2.7, 0.5])
print("scene ready")
