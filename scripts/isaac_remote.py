#!/usr/bin/env python3
"""
Isaac Sim 원격 실행 및 상태/로그 조회용 경량 CLI 유틸리티 (포트 8226)

사용 예시:
  python3 scripts/isaac_remote.py run assets/robot/mobile_manipulator/demo_bag_physics_lab/run_physics_lab.py
  python3 scripts/isaac_remote.py lab-run tier2_dualsag
  python3 scripts/isaac_remote.py lab-run tier3_deformable lying_x
  python3 scripts/isaac_remote.py lab-status
  python3 scripts/isaac_remote.py eval "import omni.usd; print(omni.usd.get_context().get_stage_url())"
"""

import argparse
import json
import os
import socket
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_HOST = os.environ.get("ISAAC_HOST", "127.0.0.1")
DEFAULT_PORT = int(os.environ.get("ISAAC_PORT", "8226"))


def send_code(code: str, host: str = DEFAULT_HOST, port: int = DEFAULT_PORT, timeout: float = 30.0):
    with socket.create_connection((host, port), timeout=timeout) as s:
        s.sendall(code.encode("utf-8"))
        chunks = []
        s.settimeout(timeout)
        while True:
            data = s.recv(65536)
            if not data:
                break
            chunks.append(data)
            # Isaac Sim code_editor는 단일 JSON 응답을 반환하므로 파싱 가능하면 즉시 종료
            raw = b"".join(chunks).decode("utf-8", errors="replace")
            try:
                return json.loads(raw)
            except json.JSONDecodeError:
                continue
    raw = b"".join(chunks).decode("utf-8", errors="replace")
    return {"status": "raw", "output": raw}


def print_resp(resp: dict):
    status = resp.get("status", "unknown")
    out = resp.get("output", "")
    if status != "ok":
        print(f"[{status}]", file=sys.stderr)
    if out:
        print(out)
    if resp.get("traceback"):
        print(resp["traceback"], file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description="Isaac Sim(8226) 원격 실행/상태 조회 CLI")
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="로컬 파이썬 파일을 Isaac Sim에서 실행")
    p_run.add_argument("script", help="실행할 .py 파일 경로")

    p_eval = sub.add_parser("eval", help="파이썬 코드 문자열을 Isaac Sim에서 실행")
    p_eval.add_argument("code", help="실행할 파이썬 코드")

    p_lrun = sub.add_parser("lab-run", help="물리 튜닝 실험실 프리셋 전환 및 로드")
    p_lrun.add_argument("preset", nargs="?", default=None, help="프리셋 이름 (생략 시 run_physics_lab.py 기본값)")
    p_lrun.add_argument("pose", nargs="?", default=None, help="초기 자세 오버라이드 (standing/lying_x/lying_y/tilted_25)")

    sub.add_parser("lab-status", help="물리 튜닝 실험실 에러 및 현재 상태/최근 결과 조회")

    args = parser.parse_args()

    if args.cmd == "run":
        path = Path(args.script)
        if not path.is_absolute():
            path = (ROOT / path).resolve()
        code = (
            f"p = {str(path)!r}\n"
            f"exec(compile(open(p, encoding='utf-8').read(), p, 'exec'), {{'__file__': p}})\n"
        )
        print_resp(send_code(code, args.host, args.port))

    elif args.cmd == "eval":
        print_resp(send_code(args.code + "\n", args.host, args.port))

    elif args.cmd == "lab-run":
        lab_entry = str((ROOT / "assets/robot/mobile_manipulator/demo_bag_physics_lab/run_physics_lab.py").resolve())
        code = (
            "import builtins\n"
            "builtins._lab_autoplay_err = None\n"
            f"builtins._lab_preset_override = {args.preset!r}\n"
            f"builtins._lab_pose_override = {args.pose!r}\n"
            f"p = {lab_entry!r}\n"
            f"exec(compile(open(p, encoding='utf-8').read(), p, 'exec'), {{'__file__': p}})\n"
        )
        print_resp(send_code(code, args.host, args.port))

    elif args.cmd == "lab-status":
        code = """
import builtins
err = getattr(builtins, "_lab_autoplay_err", None)
st = getattr(builtins, "_lab_state", None)
if err:
    print("ERR:\\n" + str(err))
else:
    print("ERR: None")
if st is None:
    print("STATE: None (Play 전)")
else:
    print("STATE:", {k: st.get(k) for k in ("phase", "t", "grip_force", "metrics")})
"""
        print_resp(send_code(code, args.host, args.port))


if __name__ == "__main__":
    main()
