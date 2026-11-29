# 4단계: Play 버튼 → 1 s 안정화 후 봉투 집기 → Tray 바구니 적재 자동 실행 (Stop 하면 봉투·로봇이 처음 자리로 돌아감 → 다시 Play 로 반복)
import builtins, carb, omni.kit.app, omni.timeline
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
PLACE = str(ROOT / "assets/robot/mobile_manipulator/demo_bag_pick/pick_place_bags.py")
START_DELAY_S = 1.0
for k in ("_ap_tl_sub", "_ap_upd_sub"):
    s = getattr(builtins, k, None)
    if s is not None: s.unsubscribe(); setattr(builtins, k, None)
tl = omni.timeline.get_timeline_interface()
builtins._ap_armed = False

def _on_update(e):
    if not builtins._ap_armed or not tl.is_playing() or tl.get_current_time() < START_DELAY_S:
        return
    from isaacsim.core.simulation_manager import SimulationManager
    if SimulationManager.get_physics_sim_view() is None:
        return
    builtins._ap_armed = False
    try:
        builtins._autoplay_err = None
        exec(compile(open(PLACE).read(), PLACE, "exec"), {"__name__": "__autoplay__", "__file__": PLACE})
        carb.log_warn("[autoplay] 봉투 집기 → 트레이 적재 시작")
    except Exception as ex:
        import traceback
        builtins._autoplay_err = traceback.format_exc()
        with open("/tmp/autoplay_err.txt", "w") as _ef:
            _ef.write(builtins._autoplay_err)
        carb.log_error(f"[autoplay] 실패: {ex}\n{builtins._autoplay_err}")

def _on_tl(e):
    if e.type == int(omni.timeline.TimelineEventType.PLAY):
        builtins._ap_armed = True
    elif e.type == int(omni.timeline.TimelineEventType.STOP):
        builtins._ap_armed = False
        s = getattr(builtins, "_pick_sub", None)
        if s is not None: s.unsubscribe(); builtins._pick_sub = None

builtins._ap_tl_sub = tl.get_timeline_event_stream().create_subscription_to_pop(_on_tl)
builtins._ap_upd_sub = omni.kit.app.get_app().get_update_event_stream().create_subscription_to_pop(_on_update)
print("autoplay armed")
