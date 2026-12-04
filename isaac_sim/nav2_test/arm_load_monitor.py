#!/usr/bin/env python3
"""팔 부하 감시 — 파지하는 동안 관절별 '목표–실제 각도 차이'와 '토크 / 최대 토크 %', 손가락 쥐는 힘 기록 (12-02 jhk)

왜: Gain Tuner 차트는 무부하·직립 자세의 응답만 보여 줌. 5 kg 봉투를 들었을 때 게인이 버티는지(처짐·토크 포화)는
    미션 중에 기록해야 함. 읽기만 함 → 파지·주행에 영향 없음.

어떻게:
  ① Isaac 안에 기록기 설치 (앱 업데이트마다, 10 Hz 로 샘플). 물리 뷰가 사라지면(Stop·장면 다시 만들기) 다시 만들고,
     어떤 에러도 밖으로 안 던짐 (12-02: 남은 물리 콜백이 사라진 뷰로 매 스텝 에러 → Isaac 멈춤 겪음)
  ② 이 스크립트가 1 s 마다 새 샘플을 가져와 CSV 에 쓰고, 5 s 마다 터미널에 한 줄 요약 (경고: 토크 80 % 넘음 / 오차 0.5° 넘음)
  ③ 끝(Ctrl+C·launch 종료)나면 기록기 제거 + 그래프 PNG (관절 오차, 토크 %, 손가락 힘, 파지 단계 표시)

토크는 드라이브 식으로 계산: τ = kp·(목표 − 실제) − kd·속도 (최대 토크에서 잘림). 손가락 힘도 같은 식 (N).
결과: logs/arm_load/<시각>.csv, .png

실행: ros2 launch … monitor:=true   (또는 따로) python3 isaac_sim/nav2_test/arm_load_monitor.py
"""
from __future__ import annotations

import csv
import json
import os
import signal
import socket
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HOST = os.environ.get("ECHO_ISAAC_HOST", "127.0.0.1")   # Isaac 코드 소켓 주소 (다른 PC 면 ECHO_ISAAC_HOST)
PORT = int(os.environ.get("ECHO_ISAAC_PORT", "8226"))
OUT_DIR = ROOT / "logs/arm_load"
FETCH_S = 1.0                  # 가져오는 주기
SUMMARY_S = 5.0                # 터미널 요약 주기
SAMPLE_HZ = 10.0               # Isaac 안 기록 주기
WARN_TAU_PCT = 80.0
WARN_ERR_DEG = 0.5
ARM_JOINTS = [f"joint_{i}" for i in range(1, 7)]
FINGERS = ["FingerNegativeSlide", "FingerPositiveSlide"]

RECORDER_CODE = r"""
import builtins, math, time
import omni.kit.app, omni.timeline
ART = "/World/arm_amr/base_link"
NAMES = __NAMES__
old = getattr(builtins, "_alm_sub", None)
if old is not None:
    old.unsubscribe()
builtins._alm = {"rows": [], "n0": 0, "view": None, "idx": None, "gain": None, "t_last": 0.0, "err": None, "t_view": 0.0}
def _alm_tick(e):
    A = builtins._alm
    try:
        tl = omni.timeline.get_timeline_interface()
        if not tl.is_playing():
            A["view"] = None; return
        now = time.time()
        if now - A["t_last"] < __DT__:
            return
        A["t_last"] = now
        v = A["view"]
        if v is None:
            if now - A["t_view"] < 1.0:
                return
            A["t_view"] = now
            from isaacsim.core.simulation_manager import SimulationManager
            v = SimulationManager.get_physics_sim_view().create_articulation_view(ART)
            names = list(v.shared_metatype.dof_names)
            A["idx"] = [names.index(n) for n in NAMES]
            A["gain"] = (v.get_dof_stiffnesses()[0].tolist(), v.get_dof_dampings()[0].tolist(), v.get_dof_max_forces()[0].tolist())
            A["view"] = v
        q = v.get_dof_positions()[0]; qt = v.get_dof_position_targets()[0]; qd = v.get_dof_velocities()[0]
        kp, kd, fm = A["gain"]
        row = [now, float(tl.get_current_time()), str((getattr(builtins, "_m13_state", None) or {}).get("phase") or "")]
        for i in A["idx"]:
            err = float(qt[i] - q[i]); tau = kp[i] * err - kd[i] * float(qd[i])
            tau = max(-fm[i], min(fm[i], tau))
            row += [err, tau, fm[i]]
        A["rows"].append(row)
        if len(A["rows"]) > 20000:
            A["n0"] += 10000; del A["rows"][:10000]
    except Exception as ex:   # 물리 뷰가 사라짐 등 → 뷰만 버리고 다음에 다시 (밖으로 안 던짐)
        A["view"] = None; A["err"] = repr(ex)[:200]
builtins._alm_sub = omni.kit.app.get_app().get_update_event_stream().create_subscription_to_pop(_alm_tick, name="arm_load_monitor")
print("@@installed")
"""
FETCH_CODE = r"""
import builtins, json
A = getattr(builtins, "_alm", None) or {}
n = __N__
rows = A.get("rows", []); n0 = A.get("n0", 0)
k = max(0, n - n0)
print("@@" + json.dumps({"n0": n0, "rows": rows[k:k + 2000], "err": A.get("err"), "live": A.get("view") is not None}))
"""
REMOVE_CODE = r"""
import builtins
s = getattr(builtins, "_alm_sub", None)
if s is not None:
    s.unsubscribe(); builtins._alm_sub = None
print("@@removed")
"""


def send(code: str, timeout: float = 10.0) -> str:
    s = socket.create_connection((HOST, PORT), timeout=timeout)
    s.sendall(code.encode("utf-8"))           # 기존 send_code 와 같은 방식 (SHUT_WR 하면 Isaac 쪽이 빈 응답)
    buf = b""
    while True:
        ch = s.recv(1 << 20)
        if not ch:
            break
        buf += ch
    s.close()
    try:
        out = json.loads(buf.decode())
        return out.get("output", "") if isinstance(out, dict) else str(out)
    except ValueError:
        return buf.decode("utf-8", "replace")


def at(out: str) -> str:
    return next((ln[2:] for ln in out.splitlines() if ln.startswith("@@")), "")


def plot(csv_path: Path, rows: list, names: list) -> Path | None:
    if len(rows) < 5:
        return None
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    try:   # 한글 글꼴 (없으면 네모로 나와도 숫자는 그대로)
        from matplotlib import font_manager
        names_ = [x.name for x in font_manager.fontManager.ttflist]
        pick = next((n for key in ("NanumGothic", "CJK", "UnDotum") for n in names_ if key in n), None)   # Noto CJK 는 한글 포함
        if pick:
            plt.rcParams["font.family"] = pick
    except Exception:  # noqa: BLE001
        pass
    plt.rcParams["axes.unicode_minus"] = False
    t = np.array([r[1] for r in rows]); t = t - t[0]
    ph = [r[2] for r in rows]
    fig, ax = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
    for j, n in enumerate(names):
        err = np.degrees([r[3 + 3 * j] for r in rows]); tau = np.array([r[4 + 3 * j] for r in rows]); fm = rows[0][5 + 3 * j]
        if n in FINGERS:
            ax[2].plot(t, np.abs(tau), label=f"{n} (최대 {fm:.0f} N)")
        else:
            ax[0].plot(t, err, label=n)
            ax[1].plot(t, 100 * np.abs(tau) / fm, label=f"{n} (최대 {fm:.0f} N·m)")
    ax[1].axhline(100, color="r", lw=0.8, ls="--")
    # 파지 단계 바뀌는 곳 표시
    for i in range(1, len(ph)):
        if ph[i] != ph[i - 1] and ph[i]:
            for a in ax:
                a.axvline(t[i], color="gray", lw=0.5, alpha=0.5)
            ax[0].text(t[i], ax[0].get_ylim()[1], ph[i], rotation=90, fontsize=6, va="top", color="gray")
    ax[0].set_ylabel("목표-실제 [°]"); ax[1].set_ylabel("토크 / 최대 [%]"); ax[2].set_ylabel("손가락 힘 [N]"); ax[2].set_xlabel("시뮬 시간 [s]")
    for a in ax:
        a.grid(alpha=0.3); a.legend(fontsize=7, ncol=3, loc="upper right")
    fig.suptitle(f"팔 부하 감시 {csv_path.stem}")
    png = csv_path.with_suffix(".png")
    fig.tight_layout(); fig.savefig(png, dpi=130); plt.close(fig)
    return png


def main() -> int:
    names = ARM_JOINTS + FINGERS
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = OUT_DIR / (time.strftime("%Y%m%d_%H%M%S") + ".csv")
    stop = {"v": False}
    signal.signal(signal.SIGINT, lambda *_: stop.__setitem__("v", True))
    signal.signal(signal.SIGTERM, lambda *_: stop.__setitem__("v", True))
    code = RECORDER_CODE.replace("__NAMES__", repr(names)).replace("__DT__", str(1.0 / SAMPLE_HZ))
    while not stop["v"]:
        try:
            if at(send(code)) == "installed":
                break
        except OSError as e:
            print(f"[부하] Isaac 연결 대기 ({e})", flush=True)
        time.sleep(3.0)
    print(f"[부하] 기록 시작 → {csv_path}", flush=True)
    rows, n, t_sum = [], 0, 0.0
    with open(csv_path, "w", newline="") as fp:
        w = csv.writer(fp)
        w.writerow(["wall", "sim_t", "phase"] + [f"{nm}_{k}" for nm in names for k in ("err_rad_or_m", "tau", "max")])
        while not stop["v"]:
            time.sleep(FETCH_S)
            try:
                d = json.loads(at(send(FETCH_CODE.replace("__N__", str(n)))) or "{}")
            except (OSError, ValueError) as e:
                print(f"[부하] 가져오기 실패 ({e})", flush=True); continue
            new = d.get("rows") or []
            n = max(n, d.get("n0", 0)) + len(new)
            for r in new:
                w.writerow(r)
            rows += new
            fp.flush()
            if new and time.time() - t_sum > SUMMARY_S:
                t_sum = time.time()
                last = new[-1]
                tau_pct = {nm: 100 * abs(r[4 + 3 * j]) / r[5 + 3 * j] for j, nm in enumerate(ARM_JOINTS) for r in [max(new, key=lambda x, j=j: abs(x[4 + 3 * j]) / x[5 + 3 * j])]}
                err_deg = {nm: max(abs(r[3 + 3 * j]) for r in new) * 57.2958 for j, nm in enumerate(ARM_JOINTS)}
                grip = max(abs(r[4 + 3 * j]) for r in new for j in (6, 7))
                jt = max(tau_pct, key=tau_pct.get); je = max(err_deg, key=err_deg.get)
                flag = ("  ⚠ 토크" if tau_pct[jt] > WARN_TAU_PCT else "") + ("  ⚠ 오차" if err_deg[je] > WARN_ERR_DEG else "")
                print(f"[부하] {last[2] or '-':<14} 최대 토크 {jt} {tau_pct[jt]:5.1f} %, 최대 오차 {je} {err_deg[je]:.3f}°, "
                      f"쥐는 힘 {grip:5.1f} N{flag}" + (f"  (기록기: {d['err']})" if d.get("err") and not d.get("live") else ""), flush=True)
    try:
        send(REMOVE_CODE)
    except OSError:
        pass
    png = plot(csv_path, rows, names)
    print(f"[부하] 끝: 샘플 {len(rows)}개 → {csv_path}" + (f", 그래프 {png}" if png else ""), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
