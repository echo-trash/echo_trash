#!/usr/bin/env python3
"""Isaac Sim VS Code 익스텐션(TCP 소켓) 원격 실행 및 파일 수신 공용 CLI/라이브러리.

- IP/포트 하드코딩 금지: 환경변수(`ISAAC_HOST`, `ISAAC_PORT`) 또는 `--host`, `--port` 인자 사용.
- 매번 소켓 보일러플레이트를 작성하거나 장황한 JSON/트레이스백을 읽지 않도록 핵심 출력만 간결하게 반환합니다.

사용 예시:
  python3 scripts/isaac_exec.py --host 10.10.0.1 --port 8227 status
  python3 scripts/isaac_exec.py --host 10.10.0.1 --port 8227 run -c "print('hello')"
  python3 scripts/isaac_exec.py --host 10.10.0.1 --port 8227 run isaac_sim/my_script.py
  python3 scripts/isaac_exec.py --host 10.10.0.1 --port 8227 pull /home/rokey/echo_trash/captures/a.npz captures/a.npz
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import socket
import sys
from pathlib import Path
from typing import Optional

DEFAULT_HOST = os.environ.get("ISAAC_HOST") or os.environ.get("ECHO_ISAAC_HOST") or "10.10.0.1"
DEFAULT_PORT = int(os.environ.get("ISAAC_PORT") or os.environ.get("ECHO_ISAAC_PORT") or "8227")
DEFAULT_TIMEOUT_S = 15.0


def exec_remote(
    code: str,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    timeout: float = DEFAULT_TIMEOUT_S,
) -> dict:
    """Isaac Sim VS Code 소켓으로 Python 코드를 실행하고 파싱된 JSON 응답을 반환합니다."""
    with socket.create_connection((host, port), timeout=timeout) as sock:
        sock.settimeout(timeout)
        sock.sendall(code.encode("utf-8"))
        buf = b""
        while True:
            chunk = sock.recv(65536)
            if not chunk:
                break
            buf += chunk
            try:
                return json.loads(buf.decode("utf-8"))
            except json.JSONDecodeError:
                continue
    raise RuntimeError(f"Empty or incomplete response from {host}:{port}")


def pull_remote_file(
    remote_path: str,
    local_path: str,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    timeout: float = 30.0,
) -> int:
    """Isaac Sim PC의 파일을 로컬로 가져옵니다. 저장된 바이트 수를 반환합니다."""
    code = f"""
import base64, os
p = {remote_path!r}
if not os.path.isfile(p):
    raise FileNotFoundError(p)
print(base64.b64encode(open(p, "rb").read()).decode("ascii"))
"""
    res = exec_remote(code, host=host, port=port, timeout=timeout)
    if res.get("status") != "ok":
        raise RuntimeError(f"{res.get('ename')}: {res.get('evalue')}")
    raw = base64.b64decode(res.get("output", "").strip())
    dst = Path(local_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(raw)
    return len(raw)


def _print_result(res: dict, full_trace: bool = False) -> int:
    if res.get("status") == "ok":
        out = (res.get("output") or "").rstrip()
        if out:
            print(out)
        return 0
    print(f"[ERROR] {res.get('ename')}: {res.get('evalue')}", file=sys.stderr)
    if full_trace:
        for line in res.get("traceback") or []:
            print(line.rstrip(), file=sys.stderr)
    else:
        tb = res.get("traceback") or []
        if tb:
            print(tb[-1].rstrip(), file=sys.stderr)
    return 1


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Compact Isaac Sim remote runner")
    parser.add_argument("--host", default=DEFAULT_HOST, help="Isaac Sim host IP (env: ISAAC_HOST)")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="Isaac Sim VS Code port (env: ISAAC_PORT)")
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S, help="Socket timeout (s)")
    parser.add_argument("--full-trace", action="store_true", help="Print full traceback on error")

    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status", help="Show compact Stage/Playing/Cameras summary")

    p_run = sub.add_parser("run", help="Run inline code (-c) or a local .py file on Isaac Sim")
    p_run.add_argument("-c", "--code", help="Inline Python code to execute")
    p_run.add_argument("file", nargs="?", help="Local Python script path to execute")

    p_pull = sub.add_parser("pull", help="Download a file from the Isaac Sim host")
    p_pull.add_argument("remote_path", help="File path on the Isaac Sim host")
    p_pull.add_argument("local_path", help="Destination path on local PC")

    args = parser.parse_args(argv)

    if args.cmd == "status":
        status_code = """
import omni.usd, omni.timeline
ctx = omni.usd.get_context()
stage = ctx.get_stage()
tl = omni.timeline.get_timeline_interface()
print(f"STAGE: {ctx.get_stage_url()}")
print(f"PLAYING: {tl.is_playing()} (t={tl.get_current_time():.2f}s)")
if stage:
    w = stage.GetPrimAtPath("/World")
    if w:
        print("WORLD:", [c.GetName() for c in w.GetChildren()[:20]])
    cams = [str(p.GetPath()) for p in stage.Traverse() if p.GetTypeName() == "Camera" and not str(p.GetPath()).startswith("/OmniverseKit_")]
    print("CAMERAS:", cams[:10])
"""
        res = exec_remote(status_code, host=args.host, port=args.port, timeout=args.timeout)
        return _print_result(res, full_trace=args.full_trace)

    if args.cmd == "run":
        if args.code:
            code = args.code
        elif args.file:
            code = Path(args.file).read_text(encoding="utf-8")
        else:
            parser.error("Provide -c 'code' or a script file path")
        res = exec_remote(code, host=args.host, port=args.port, timeout=args.timeout)
        return _print_result(res, full_trace=args.full_trace)

    if args.cmd == "pull":
        size = pull_remote_file(
            args.remote_path, args.local_path, host=args.host, port=args.port, timeout=max(args.timeout, 30.0)
        )
        print(f"PULLED: {args.local_path} ({size} bytes)")
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
