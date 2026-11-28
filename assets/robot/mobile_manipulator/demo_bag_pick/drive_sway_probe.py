# 주행 흔들림 비교 시험 (Isaac Script Editor 에서 exec) — 팔 모델별로 같은 cmd_vel 순서를 줘서 차체 기울기·그리퍼 흔들림 비교
#
# 사용법 (팔 하나당 2번 실행):
#   ① Stop 상태에서 실행 → 씬 준비: 복도 + Arm AMR 만 (Tray 없음), 데모 위치(-2.5, -1.7, 180°, 앞이 넓은 곳)로 이동
#      builtins._arm_variant 로 팔 선택 ("m0609c" / "m1013a")
#   ② Play 누른 뒤 다시 실행 → 기록 시작 (RECORD_S 초). 바로 다른 터미널에서 drive_sway_cmd.py 실행
#      끝나면 test_results/drive_sway_<팔>.json 저장
#
# 측정값 (물리 스텝마다, 텐서 뷰만 사용 — 물리 콜백 안에서 OmniGraph 읽기 금지 (Isaac 멈춤, WORKLOG))
#   - 차체 기울기 (deg): 차체 z 축과 월드 z 축 사이 각
#   - 그리퍼 흔들림 (mm): 차체 좌표계에서 본 Housing 위치가 정지 상태(기록 시작 0.5 s 평균)에서 벗어난 거리
#   - 차체 속도·각속도 (급정지 시점 찾기용)
import builtins, json, os
from pathlib import Path
import numpy as np
import omni.timeline, omni.usd, omni.physx

RECORD_S = 30.0                       # 기록 시간 (s). drive_sway_cmd.py 순서 전체(약 22 s)보다 길게
DEMO_POSE = (-2.5, -1.7, 180.0)       # spawn_bags.py 의 데모 위치 (x, y, yaw_deg)
SAVE_EVERY = 2                        # 물리 스텝 몇 번마다 저장 (120 Hz → 60 Hz)


def _repo_root():
    if os.environ.get("ECHO_TRASH_ROOT"):
        return Path(os.environ["ECHO_TRASH_ROOT"]).resolve()
    f = globals().get("__file__")
    if f:
        return Path(f).resolve().parents[4]
    raise RuntimeError("ECHO_TRASH_ROOT 환경변수를 저장소 루트로 지정하세요")


ROOT = _repo_root()
tl = omni.timeline.get_timeline_interface()
VARIANT = getattr(builtins, "_arm_variant", None) or "m0609c"

if not tl.is_playing():
    # ---------- ① 씬 준비 ----------
    # 봉투 집기 데모의 autoplay 가 남아 있으면 Play 때 집기가 실행됨 → 끔
    for k in ("_ap_tl_sub", "_ap_upd_sub", "_pick_sub", "_sway_sub"):
        s = getattr(builtins, k, None)
        if s is not None:
            s.unsubscribe(); setattr(builtins, k, None)
    builtins._with_tray = False          # 회전 시 옆 Tray 와 부딪히지 않게 Arm 만
    builtins._arm_variant = VARIANT
    f = ROOT / "assets/robot/mobile_manipulator/demo_bag_pick/setup_scene.py"
    exec(compile(f.read_text(), str(f), "exec"), {"__file__": str(f), "__name__": "__sway_setup__"})
    from pxr import UsdGeom, Gf
    st = omni.usd.get_context().get_stage()
    xf = UsdGeom.Xformable(st.GetPrimAtPath("/World/arm_amr")); xf.ClearXformOpOrder()
    xf.AddTranslateOp().Set(Gf.Vec3d(DEMO_POSE[0], DEMO_POSE[1], 0.0)); xf.AddRotateZOp().Set(DEMO_POSE[2])
    from isaacsim.core.utils.viewports import set_camera_view
    set_camera_view(eye=[DEMO_POSE[0] + 1.5, DEMO_POSE[1] + 3.0, 2.0], target=[DEMO_POSE[0] - 1.0, DEMO_POSE[1], 0.8])
    builtins._with_tray = True           # 다른 스크립트 기본값 복구
    print(f"[sway] 준비 완료 ({VARIANT}). Play 누른 뒤 이 파일을 다시 실행하세요.")
else:
    # ---------- ② 기록 ----------
    from isaacsim.core.simulation_manager import SimulationManager
    s = getattr(builtins, "_sway_sub", None)
    if s is not None:
        s.unsubscribe(); builtins._sway_sub = None
    sv = SimulationManager.get_physics_sim_view()
    v = sv.create_articulation_view("/World/arm_amr/base_link")
    names = list(v.shared_metatype.link_names)
    I_BASE, I_TOOL = names.index("base_link"), names.index("Housing")

    def _rot(q):   # x, y, z, w → 3x3
        x, y, z, w = q
        return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                         [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                         [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])

    REC = {"variant": VARIANT, "t": [], "tilt_deg": [], "tool_rel": [], "base_xy": [], "yaw_deg": [], "v": [], "wz": [], "n": 0, "done": False}
    builtins._sway = REC
    out = ROOT / f"assets/robot/mobile_manipulator/test_results/drive_sway_{VARIANT}.json"

    def on_step(dt):
        if REC["done"]:
            return
        REC["n"] += 1
        tnow = REC["n"] * dt
        if REC["n"] % SAVE_EVERY == 0:
            T = v.get_link_transforms().reshape(len(names), 7)
            Rb = _rot(T[I_BASE, 3:7]); pb = T[I_BASE, :3]
            rel = Rb.T @ (T[I_TOOL, :3] - pb)                       # 차체 좌표계에서 본 그리퍼 위치
            vel = v.get_link_velocities().reshape(len(names), 6)[I_BASE]
            REC["t"].append(round(tnow, 4))
            REC["tilt_deg"].append(float(np.degrees(np.arccos(np.clip(Rb[2, 2], -1, 1)))))
            REC["tool_rel"].append(rel.round(5).tolist())
            REC["base_xy"].append(pb[:2].round(4).tolist())
            REC["yaw_deg"].append(float(np.degrees(np.arctan2(Rb[1, 0], Rb[0, 0]))))
            REC["v"].append(float(np.linalg.norm((Rb.T @ vel[:3])[:2])))
            REC["wz"].append(float(vel[5]))
        if tnow >= RECORD_S:
            REC["done"] = True
            out.write_text(json.dumps({k: REC[k] for k in REC if k != "done"}))
            print(f"[sway] 기록 끝 → {out}", flush=True)

    builtins._sway_sub = omni.physx.get_physx_interface().subscribe_physics_step_events(on_step)
    print(f"[sway] 기록 시작 ({VARIANT}, {RECORD_S:.0f} s). 지금 drive_sway_cmd.py 를 실행하세요.")
