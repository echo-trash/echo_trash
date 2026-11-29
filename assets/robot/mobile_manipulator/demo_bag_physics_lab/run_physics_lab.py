"""
물리 튜닝 실험실 원클릭 실행 스크립트 (VS Code 'Run Remotely' 또는 Isaac Sim Script Editor용)

사용법:
  1. 아래 PRESET 이름(또는 bag_physics_presets.py 안의 숫자)을 원하는 값으로 바꿉니다.
  2. VS Code에서 이 파일을 열고 'Run Remotely' 실행 (또는 Isaac Sim Script Editor에서 실행).
  3. Isaac Sim에서 Play 버튼을 누르면 집기 -> 인양 -> 미니 바구니 하차 -> 정량 로그 출력이 자동 실행됩니다.
"""

# ===========================================================================
# [여기만 바꿔서 실행하세요]
# 사용 가능한 프리셋:
#   - "tier1_baseline"        : 기존 기본 강체 (기준선)
#   - "tier1_compliant_soft"  : Tier 1 권장 (저중심 + 고감쇠 + Compliant 비닐 접촉, 20L 5kg)
#   - "tier1_compliant_10l"   : Tier 1 10L (3kg)
#   - "tier1_slippery_stress" : Tier 1 미끄러운 비닐 스트레스 테스트
#   - "tier2_dualsag"         : Tier 2 상단 매듭 + 하단 몸통 2분할 탄성 처짐
#   - "tier3_deformable"      : Tier 3 FEM 볼륨 연체 실시간 구겨짐 (GPU PhysX 자동 활성화)
# ===========================================================================
PRESET = "tier1_compliant_soft"
POSE_MODE = None  # None = 프리셋 기본값 | "standing" | "lying_x" | "lying_y" | "tilted_25"


import builtins
import importlib.util
import os
import shutil
import traceback
from pathlib import Path

import omni.timeline


def _repo_root() -> Path:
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
LAB_DIR = ROOT / "assets/robot/mobile_manipulator/demo_bag_physics_lab"

# 캐시 제거 (프리셋 수정 직후 즉시 반영)
pycache = LAB_DIR / "__pycache__"
if pycache.is_dir():
    shutil.rmtree(pycache, ignore_errors=True)


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


presets_mod = _load_mod("_lab_presets", LAB_DIR / "bag_physics_presets.py")
active_preset = getattr(builtins, "_lab_preset_override", None) or PRESET
active_pose = getattr(builtins, "_lab_pose_override", None) if hasattr(builtins, "_lab_pose_override") else POSE_MODE
cfg = presets_mod.get_preset(active_preset, pose_override=active_pose)

builtins._lab_preset = active_preset
builtins._lab_pose_override = active_pose
builtins._lab_use_gpu = (int(cfg["tier"]) == 3)

# 1) 초경량 격리 씬 구성 (Arm AMR 1대 + 미니 바구니 1개)
scene_mod = _load_mod("_lab_scene", LAB_DIR / "setup_lab_scene.py")
scene_mod.setup_lab_scene(use_gpu_dynamics=builtins._lab_use_gpu)

# 2) 선택 프리셋으로 쓰레기 봉투 1개 스폰
spawn_mod = _load_mod("_lab_spawn", LAB_DIR / "spawn_lab_bag.py")
spawn_mod.spawn_lab_bag(preset_name=active_preset, pose_override=active_pose)

# 3) Play 트리거 등록 (Play 누르면 lab_pick_place.py 자동 실행)
prev_tl = getattr(builtins, "_lab_tl_sub", None)
if prev_tl is not None:
    try:
        prev_tl.unsubscribe()
    except Exception:
        pass
    builtins._lab_tl_sub = None

tl = omni.timeline.get_timeline_interface()


def _on_timeline(ev):
    if ev.type == int(omni.timeline.TimelineEventType.PLAY):
        try:
            exec(compile((LAB_DIR / "lab_pick_place.py").read_text(encoding="utf-8"), str(LAB_DIR / "lab_pick_place.py"), "exec"), {"__file__": str(LAB_DIR / "lab_pick_place.py")})
        except Exception:
            tb = traceback.format_exc()
            builtins._lab_autoplay_err = tb
            Path("/tmp/lab_autoplay_err.txt").write_text(tb, encoding="utf-8")
            print("[LabAutoplay ERROR]\n" + tb)
    elif ev.type == int(omni.timeline.TimelineEventType.STOP):
        s = getattr(builtins, "_lab_pick_sub", None)
        if s is not None:
            try:
                s.unsubscribe()
            except Exception:
                pass
            builtins._lab_pick_sub = None


builtins._lab_tl_sub = tl.get_timeline_event_stream().create_subscription_to_pop(_on_timeline, name="lab_autoplay_tl")
print("=" * 72)
print(f"[LabReady] preset='{active_preset}' (Tier {cfg['tier']}) — {cfg['description']}")
print("           Isaac Sim에서 Play 버튼을 누르면 실험이 자동 시작됩니다!")
print("=" * 72)
