"""demo_bag_pick 원클릭 실행 런처 (setup_scene + spawn_bags + autoplay + F9/Ctrl+F9 녹화기)."""

import os
from pathlib import Path


def _demo_dir() -> Path:
    if os.environ.get("ECHO_TRASH_ROOT"):
        return Path(os.environ["ECHO_TRASH_ROOT"]).resolve() / "assets/robot/mobile_manipulator/demo_bag_pick"
    f = globals().get("__file__")
    if f:
        p = Path(f).resolve()
        for parent in [p] + list(p.parents):
            if (parent / "AGENTS.md").is_file():
                return parent / "assets/robot/mobile_manipulator/demo_bag_pick"
    for cand in (Path.home() / "workspace" / "echo_trash", Path.home() / "echo_trash"):
        if (cand / "AGENTS.md").is_file():
            return cand / "assets/robot/mobile_manipulator/demo_bag_pick"
    raise RuntimeError("ECHO_TRASH_ROOT 환경변수를 저장소 루트로 지정하세요.")


DEMO_DIR = _demo_dir()
REPO_ROOT = DEMO_DIR.parents[3]

for fname in ("setup_scene.py", "spawn_bags.py", "autoplay.py"):
    fp = str(DEMO_DIR / fname)
    exec(compile(open(fp, encoding="utf-8").read(), fp, "exec"), {"__name__": "__main__", "__file__": fp})
    if fname == "setup_scene.py":
        # Play 시작 전에 파지 데모에 불필요한 센서/주행 그래프 차단 + 물리 60Hz 경량화 (CPU 80~90% 병목 해소)
        import omni.usd
        from pxr import PhysxSchema
        _st = omni.usd.get_context().get_stage()
        _ps = _st.GetPrimAtPath("/physicsScene")
        if _ps.IsValid():
            PhysxSchema.PhysxSceneAPI(_ps).CreateTimeStepsPerSecondAttr(60)
        import builtins as _bi
        # 재배치 데모(pick_with_reposition.py)는 Arm AMR 을 cmd_vel 로 움직여야 하므로 Arm 주행 그래프는 살려 둠 (11-30)
        _keep_arm = bool(getattr(_bi, "_keep_arm_drive", False))
        for _base in ("/World/arm_amr", "/World/tray_amr"):
            for _gn in ("ROS_Odometry", "steering_wheel_controller"):
                if _keep_arm and _base == "/World/arm_amr" and _gn == "steering_wheel_controller":
                    continue
                _gp = _st.GetPrimAtPath(f"{_base}/{_gn}")
                if _gp.IsValid():
                    _gp.SetActive(False)
        _arm_ros = _st.GetPrimAtPath("/World/arm_amr/ROS_Sensors")
        if _arm_ros.IsValid():
            _arm_ros.SetActive(False)
        for _hn in (
            "PublishJointState", "TF_Sensors", "TF_Tray",
            "FrontCamRenderProduct", "FrontCamRGB", "FrontCamDepth", "FrontCamPoints", "FrontCamInfo",
            "LidarRenderProduct", "LidarScan", "LidarScanAssembler",
        ):
            _p = _st.GetPrimAtPath(f"/World/tray_amr/ROS_Sensors/{_hn}")
            if _p.IsValid():
                _p.SetActive(False)

rec_fp = str(REPO_ROOT / "isaac_sim" / "troubleshoot_recorder.py")
if Path(rec_fp).is_file():
    exec(compile(open(rec_fp, encoding="utf-8").read(), rec_fp, "exec"), {"__name__": "__main__", "__file__": rec_fp})

print("[run_all] 데모 세팅 완료! Play 버튼을 눌러 확인하세요.")
