#!/usr/bin/env python3
"""jhk 미션 코드(127.0.0.1:8227 로 Isaac 에 코드 전송) → 원격 Isaac(10.10.0.1:8226) 중계기.

- 보내는 코드 안의 로컬 저장소 경로(/home/changro/echo_trash_jhk)를 원격 경로(/home/rokey/echo_trash_jhk_pc)로 바꿈
  (jhk 코드는 Isaac 이 같은 PC 에 있다고 보고 '이 파일을 열어 실행해' 라고 보냄)
- nav_spawn_bag.py 실행 뒤에는 원격이 만든 nav_bag_target.json 을 로컬로 복사 (go_to_bag·mission_runner 가 로컬에서 읽음)
jhk 코드는 수정하지 않음.  사용: python3 changro_integration/isaac_proxy.py
"""
import argparse
import base64
import json
import socket
import threading
from pathlib import Path

LOCAL_ROOT = str(Path(__file__).resolve().parents[1])
TARGET_REL = "assets/robot/mobile_manipulator/test_results/nav_bag_target.json"


def remote_call(host, port, code, timeout=600):
    with socket.create_connection((host, port), timeout=timeout) as sk:
        sk.sendall(code.encode("utf-8"))
        buf = b""
        while True:
            ch = sk.recv(65536)
            if not ch:
                break
            buf += ch
    return buf


def pull_target(a):
    code = (f"import base64\nfrom pathlib import Path\np = Path({a.remote_root + '/' + TARGET_REL!r})\n"
            "print('@@' + (base64.b64encode(p.read_bytes()).decode() if p.is_file() else ''))\n")
    try:
        out = json.loads(remote_call(a.host, a.port, code, 30).decode()).get("output", "")
        b64 = next(l for l in out.splitlines() if l.startswith("@@"))[2:]
        if b64:
            dst = Path(LOCAL_ROOT) / TARGET_REL
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(base64.b64decode(b64))
            print(f"[proxy] nav_bag_target.json 로컬로 복사 ({dst})", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"[proxy] nav_bag_target.json 복사 실패: {e}", flush=True)


def handle(cl, a):
    try:
        cl.settimeout(0.4)
        data = b""
        while True:                       # jhk 코드는 보낸 뒤 소켓을 닫지 않음 → 0.4 s 조용하면 끝으로 봄
            try:
                ch = cl.recv(65536)
            except socket.timeout:
                if data:
                    break
                continue
            if not ch:
                break
            data += ch
        if not data:                      # 연결 확인용 접속 (실행 스크립트가 중계기 켜짐 확인) → 무시
            return
        code = data.decode("utf-8", "replace").replace(LOCAL_ROOT, a.remote_root)
        resp = remote_call(a.host, a.port, code)
        cl.settimeout(None)
        cl.sendall(resp)
        if "setup_scene" in code:
            try:   # 엘리베이터 카를 처음부터 2층에 (장면이 Stop 인 이때)
                import sys as _sys
                _sys.path.insert(0, str(Path(__file__).resolve().parent))
                import elevator_start_upper
                from closed_loop_grasp.isaac_adapter import IsaacRemoteSession
                print("[proxy] 엘리베이터:", elevator_start_upper.apply(IsaacRemoteSession(host=a.host, port=a.port, timeout=60)), flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"[proxy] 엘리베이터 2층 배치 실패: {e}", flush=True)
        if "nav_spawn_bag" in code:
            try:   # 봉투 3개를 changro 시험 봉투 설정으로 (균일 스케일·2.5 kg·유연 재질). Stop 인 지금 넣으면 다음 Play 부터
                import sys as _sys
                _sys.path.insert(0, str(Path(__file__).resolve().parent))
                import bags_like_test
                from closed_loop_grasp.isaac_adapter import IsaacRemoteSession
                r = bags_like_test.apply(IsaacRemoteSession(host=a.host, port=a.port, timeout=90), a.remote_root, LOCAL_ROOT)
                print(f"[proxy] 봉투 {len(r['bags'])}개 시험 설정 적용, {r['soft']}", flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"[proxy] 봉투 설정 실패: {e}", flush=True)
            pull_target(a)
    except Exception as e:  # noqa: BLE001
        print(f"[proxy] 오류: {e}", flush=True)
    finally:
        cl.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="10.10.0.1")
    ap.add_argument("--port", type=int, default=8226)
    ap.add_argument("--listen", type=int, default=8227)
    ap.add_argument("--remote-root", default=__import__("os").environ.get("ECHO_REMOTE_ROOT", "/home/rokey/echo_trash_jhk_pc"))
    a = ap.parse_args()
    sv = socket.socket(); sv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sv.bind(("127.0.0.1", a.listen)); sv.listen(16)
    print(f"[proxy] 127.0.0.1:{a.listen} → {a.host}:{a.port}, 경로 {LOCAL_ROOT} → {a.remote_root}", flush=True)
    while True:
        cl, _ = sv.accept()
        threading.Thread(target=handle, args=(cl, a), daemon=True).start()


if __name__ == "__main__":
    main()
