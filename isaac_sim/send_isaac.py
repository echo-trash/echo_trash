"""Isaac Sim VS Code 익스텐션 소켓으로 파이썬 파일을 실행시키는 전송기.
사용: python3 send_isaac.py <script.py> [--port 8226] [--host 127.0.0.1]
__file__ 을 실제 경로로 넣어 exec 하므로 스크립트가 자기 폴더 기준 경로를 찾을 수 있음.
"""
import argparse, json, os, socket
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("script")
ap.add_argument("--host", default=os.environ.get("ECHO_ISAAC_HOST", "127.0.0.1"))
ap.add_argument("--port", type=int, default=int(os.environ.get("ECHO_ISAAC_PORT", "8226")))
a = ap.parse_args()
fp = str(Path(a.script).resolve())

code = (
    f"__file__ = {fp!r}\n"
    f"exec(compile(open({fp!r}, encoding='utf-8').read(), {fp!r}, 'exec'), globals())\n"
)
s = socket.create_connection((a.host, a.port), timeout=600)
s.sendall(code.encode("utf-8"))
buf = b""
while True:
    chunk = s.recv(65536)
    if not chunk:
        break
    buf += chunk
s.close()
try:
    r = json.loads(buf.decode("utf-8"))
    print(r.get("status"), "\n", r.get("output", ""))
except Exception:
    print(buf.decode("utf-8", "replace"))
