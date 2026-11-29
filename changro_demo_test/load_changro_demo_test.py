"""원클릭으로 changro_demo_test 씬을 Isaac Sim에 여는 로더 스크립트.

사용법 (Isaac Sim Script Editor / VS Code Isaac Sim 확장 / run_remote.py):
  - ECHO_TRASH_REPO 환경변수 또는 이 파일 경로 기준으로 changro_demo_test.usd를 자동으로 엽니다.
  - Ranger Mini ROS 2 주행에 필요한 ScriptNode opt-in과 엘리베이터 앞 뷰 카메라를 함께 설정합니다.
"""

import os
from pathlib import Path

import carb
import omni.timeline
import omni.usd


class ChangroDemoTestTask:
    """changro_demo_test 스테이지 로드 및 초기 뷰 구성을 담당하는 Task."""

    def __init__(self, usd_path: Path) -> None:
        self.usd_path = usd_path.resolve()
        if not self.usd_path.is_file():
            raise FileNotFoundError(f"USD 파일을 찾을 수 없습니다: {self.usd_path}")

    def load(self) -> bool:
        carb.settings.get_settings().set("/app/omni.graph.scriptnode/opt_in", True)
        omni.timeline.get_timeline_interface().stop()
        ok = omni.usd.get_context().open_stage(str(self.usd_path))
        if ok:
            try:
                from isaacsim.core.utils.viewports import set_camera_view

                set_camera_view(eye=[-6.9, -0.8, 3.5], target=[-6.9, 2.6, 0.4])
            except Exception:
                pass
        return bool(ok)


def _resolve_usd_path() -> Path:
    if os.environ.get("ECHO_TRASH_REPO"):
        return (
            Path(os.environ["ECHO_TRASH_REPO"]).expanduser()
            / "changro_demo_test"
            / "changro_demo_test.usd"
        )
    if "__file__" in globals():
        return Path(__file__).resolve().parent / "changro_demo_test.usd"
    for cand in (
        Path.home() / "echo_trash" / "changro_demo_test" / "changro_demo_test.usd",
        Path.home() / "workspace" / "echo_trash" / "changro_demo_test" / "changro_demo_test.usd",
    ):
        if cand.is_file():
            return cand
    raise FileNotFoundError("ECHO_TRASH_REPO 환경변수를 echo_trash 저장소 루트로 지정하세요.")


def main() -> None:
    task = ChangroDemoTestTask(_resolve_usd_path())
    ok = task.load()
    print(f"[changro_demo_test] open_stage={ok} ({task.usd_path})")


if __name__ in ("__main__", "isaacsim.code_editor.vscode.extension"):
    main()
