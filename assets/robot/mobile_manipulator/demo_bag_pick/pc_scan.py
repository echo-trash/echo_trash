#!/usr/bin/env python3
"""손목 카메라로 봉투 점군만 찍어서 우리 파지(pick_place_bags)에 넘김 (12-01 jhk, WORKLOG 59).

왜:
  우리 파지 플래너는 처음부터 '점군만 입력' 으로 설계됨 (target_geometry.TargetGeometryProvider).
  지금까지는 봉투 3D 모델(USD 메시)에서 점군을 뽑았고, 카메라 점군 자리(PointCloudGeometryProvider)는 비어 있었음
  ("추후 Part 3 RGB-D 비전 노드 연동용 어댑터 스켈레톤").
  팀원(changro) 점군 파지에서 '찍는 부분' 만 떼어 와서 그 자리에 꽂음. 잡을 곳 계산·충돌 회피·IK·운반·재배치는 우리 코드 그대로.

하는 일 (Isaac 밖, 시스템 Python — 팀원 closed_loop_grasp 모듈을 가져다 씀, 팀원 파일은 안 고침):
  ① 1축을 봉투 쪽으로 돌린 관측 자세 + 바퀴 브레이크 (팀원 attach)
  ② 대기 자세 + 좌·우 비스듬한 시점 촬영 → 'trash_bag' 마스크 → 봉투 표면 점 (팀원 촬영 로직과 같음)
     시점 이동은 들기 → 1축 회전 → 내리기 (transit_plan) + 벽·문·자기 차체·Tray 바구니 검사
  ③ 점군을 월드 좌표로 Isaac 의 builtins._pc_scan 에 넣음 → pick_place_bags 가 PointCloudGeometryProvider 로 읽음
  ④ 팀원 팔 제어·브레이크 해제 (다음은 우리 nav_pick_bag 이 팔을 잡음)

사용 (어댑터가 자동 실행, --pick camera):
  python3 assets/robot/mobile_manipulator/demo_bag_pick/pc_scan.py --door Door_1_North --port 8226
종료 코드: 0 = 점군 넘김, 1 = 실패 (결과는 logs/pc_scan/<문>/scan.json)
"""
from __future__ import annotations

import argparse
import os
import json
import math
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "changro_integration"))
import pc_pick as PC  # noqa: E402  (ENV_BOXES_CODE·RELEASE_CODE·at 재사용, main 은 안 부름)
import closed_loop_grasp.wrist_surface_grasp as W  # noqa: E402
from closed_loop_grasp.config import GraspSystemConfig  # noqa: E402
from closed_loop_grasp.isaac_adapter import IsaacObservationSource, IsaacRemoteSession, ReplicatorMaskProvider  # noqa: E402

TARGET_JSON = ROOT / "assets/robot/mobile_manipulator/test_results/nav_bag_target.json"
LOOK_J26_DEG = (-20.0, 105.0, 0.0, 60.0, -180.0)   # 관측 자세 2~6축 (팀원 pc_pick 과 같음)
SIDE_VIEWS = ((70, 55, 40), (50, 62, 74), (0.60, 0.70), (0, 90, -90, 180))   # 방위°, 고각°, 거리 m, 롤° (팀원과 같음)
MIN_POINTS = 300                # 이보다 적으면 실패 (봉투가 안 보임)
SEND_VOXEL_M = 0.01             # Isaac 으로 보낼 때 1 cm 복셀로 줄임 (우리 플래너는 2.5 cm 로 다시 줄임)
SCAN_VMAX = 0.5
CLOUDS: list = []               # (시점 이름, 점들 base_link) — 뷰포트 표시용
# 12-01 문 2: 봉투가 벽에 붙어(벽면까지 ~3 cm) 옆 시점이 전부 벽 5 cm 기준에 걸림 (가장 여유 있는 시점 3.9 / 4.8 cm)
#   → 정면 한 장만 찍힘 → 우리 플래너가 봉투 폭 7 cm(실제 18), 잡을 점 5 cm 앞으로 계산 → 얕게 쥐어 grip_force_low.
#   시점 찾기를 단계식으로: 문 1·3처럼 1단계에서 찾으면 예전과 똑같음. (이름, 고각들°, 벽 여유 m)
VIEW_STAGES = (("기본", (50, 62, 74), None),           # None = 팀원 기준 그대로 (W.TRANSIT_CLEAR 5 cm)
               ("벽 3 cm", (50, 62, 74), 0.03),       # 파지 후보의 '벽 3 cm 이내 탈락' 과 같은 값
               ("높은 시점", (82,), 0.03))            # 위에서 내려다봄 (벽 쪽으로 덜 들어감)


# 12-02 (WORKLOG 65): 한 구역에 봉투 여러 개 → 'trash_bag' 라벨 마스크에 옆 봉투까지 같이 찍힘 (라벨이 봉투마다가 아님)
#   → 위에서 본 평면 격자로 점을 덩어리로 나눠, 목표 봉투에 가장 가까운 덩어리만 남김 (봉투 사이 틈 ≥ 격자 2칸이면 분리)
CLUSTER_CELL_M = 0.02
CLUSTER_MIN_PTS = 30
TARGET_B: np.ndarray | None = None   # 목표 봉투 위치 (base_link xy). main 이 정함


def target_cluster(P: np.ndarray, ref_xy) -> np.ndarray:
    """P (N,3) 를 xy 격자 8-이웃 연결로 덩어리 → ref_xy 에 가장 가까운 덩어리만. 덩어리 하나면 그대로"""
    if ref_xy is None or len(P) < CLUSTER_MIN_PTS:
        return P
    cells = np.floor(P[:, :2] / CLUSTER_CELL_M).astype(np.int64)
    keys = {tuple(c) for c in cells}
    lab, k = {}, 0
    for c0 in keys:
        if c0 in lab:
            continue
        stack = [c0]; lab[c0] = k
        while stack:
            cx, cy = stack.pop()
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    nb = (cx + dx, cy + dy)
                    if nb in keys and nb not in lab:
                        lab[nb] = k; stack.append(nb)
        k += 1
    if k <= 1:
        return P
    L = np.array([lab[tuple(c)] for c in cells])
    best, bd = None, 1e9
    for i in range(k):
        m = L == i
        if m.sum() < CLUSTER_MIN_PTS:
            continue
        d = float(np.min(np.linalg.norm(P[m, :2] - np.asarray(ref_xy)[None, :], axis=1)))   # 덩어리에서 목표까지 가장 가까운 점
        if d < bd:
            best, bd = m, d
    if best is None:
        return P
    print(f"[scan] 봉투 덩어리 {k}개 중 목표 쪽 하나만 ({int(best.sum())}/{len(P)}점, 목표까지 {bd * 100:.1f} cm)", flush=True)
    return P[best]


def _pts(obs) -> np.ndarray:
    P = W.surface_points(obs)
    return target_cluster(P, None if TARGET_B is None else TARGET_B[:2])


def voxel(P: np.ndarray, v: float) -> np.ndarray:
    k = np.floor(P / v).astype(np.int64)
    _, idx = np.unique(k, axis=0, return_index=True)
    return P[np.sort(idx)]


def scan(s, backend, arm, cam, out: Path):
    """팀원 grasp_place 의 촬영 부분과 같은 순서 (대기 → 좌 → 우). 반환: 점들(base_link), 시점 이름들"""
    q_home = arm.q()
    o0 = cam.get_observation()
    P, names = [_pts(o0)], ["home"]
    T_h_cam = np.linalg.inv(backend.fk(q_home)[-1]) @ o0.T_base_cam
    lo0, hi0 = P[0].min(0), P[0].max(0)
    c0 = np.array([lo0[0] + 0.5 * (hi0[1] - lo0[1]), 0.5 * (lo0[1] + hi0[1]), 0.5 * hi0[2]])
    keep_lo = np.array([lo0[0], lo0[1], 0.0]) - W.KEEP_PAD_M
    keep_hi = np.array([lo0[0] + (hi0[1] - lo0[1]), hi0[1], hi0[2]]) + W.KEEP_PAD_M
    keep_ok = lambda qq: (W.box_clear(W.arm_points(backend, qq), keep_lo, keep_hi) > 0.0
                          and W.arm_points(backend, qq)[:, 2].min() > 0.05)
    print(f"[scan] 대기 자세 {len(P[0])}점", flush=True)
    u = c0[:2] / np.linalg.norm(c0[:2])
    angs, _els, dists, rolls = SIDE_VIEWS
    clear0 = W.TRANSIT_CLEAR
    for name, az in (("left", 1), ("right", -1)):
        done = False
        for stage, els, clr in VIEW_STAGES:
          W.TRANSIT_CLEAR = clear0 if clr is None else clr
          for ang in angs:
            for el in els:
                for d in dists:
                    r = math.radians(az * ang)
                    dir_xy = -np.array([u[0] * math.cos(r) - u[1] * math.sin(r), u[0] * math.sin(r) + u[1] * math.cos(r)])
                    e = math.radians(el)
                    camp = np.array([c0[0] + d * math.cos(e) * dir_xy[0], c0[1] + d * math.cos(e) * dir_xy[1], c0[2] + d * math.sin(e)])
                    for roll in rolls:
                        R = np.eye(4); rr = math.radians(roll)
                        R[:3, :3] = [[math.cos(rr), -math.sin(rr), 0], [math.sin(rr), math.cos(rr), 0], [0, 0, 1]]
                        q, ok, err = backend.ik(W.look_at(camp, c0) @ R @ np.linalg.inv(T_h_cam), q_home, iters=100)
                        if not ok or err > 0.01:
                            continue
                        tr = W.transit_plan(backend, q_home, q, keep_ok)
                        if tr is None:
                            continue
                        for qq in tr:
                            arm.goto(qq, SCAN_VMAX)
                        time.sleep(0.5)
                        P.append(_pts(cam.get_observation())); names.append(name)
                        print(f"[scan] {name}: 방위 {az * ang}° 고각 {el}° 거리 {d} m → {len(P[-1])}점 (이동 {len(tr)}단계, {stage})", flush=True)
                        for qq in list(reversed(tr[:-1])) + [q_home]:
                            arm.goto(qq, SCAN_VMAX)
                        done = True
                        break
                    if done: break
                if done: break
            if done: break
          if done: break
        W.TRANSIT_CLEAR = clear0
        if not done:
            print(f"[scan] {name}: 안전한 시점 없음 (3단계 모두)", flush=True)
    if ("left" not in names or "right" not in names) and len(P[0]):
        # 옆 시점이 하나라도 없음: 뒷면(벽 쪽)이 비어 폭·중심이 틀어짐 → 봉투를 대략 둥글다고 보고 앞면을 중심 기준으로 뒤쪽에 반사
        #   오프라인(문 2 점군): 정면만 폭 7 cm·잡을 점 x 0.682 / +반사 21 cm·0.753 / 정면+왼쪽 14 cm·0.715 / +반사 20 cm·0.749 (정답 18 cm·0.733)
        #   중심 깊이 = 앞면 최소 x + 옆 폭의 절반 (팀원 c0 추정과 같은 가정). 반사한 점은 표시·로그에서 'mirror'
        P0 = P[0]
        cx = float(P0[:, 0].min() + 0.5 * (P0[:, 1].max() - P0[:, 1].min()))
        Pm = P0.copy(); Pm[:, 0] = 2.0 * cx - Pm[:, 0]
        P.append(Pm); names.append("mirror")
        print(f"[scan] 옆 시점 부족 {names} → 뒷면 반사로 채움 (중심 깊이 {cx:.3f} m, {len(Pm)}점)", flush=True)
    CLOUDS[:] = list(zip(names, P))
    return np.vstack(P), names


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--door", required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=int(os.environ.get("ECHO_ISAAC_PORT", "8226")))
    ap.add_argument("--bag-path", default=None, help="구역에 봉투가 여러 개일 때 찍을 봉투 (어댑터가 지정). 없으면 문의 첫 봉투")
    a = ap.parse_args()
    out = ROOT / "logs/pc_scan" / a.door; out.mkdir(parents=True, exist_ok=True)
    s = IsaacRemoteSession(host=a.host, port=a.port, timeout=90)
    res, attached, ok = {"door": a.door, "ok": False}, False, False
    try:
        PC.set_state(s, "scan_prepare")
        t = json.loads(TARGET_JSON.read_text(encoding="utf-8"))
        t = t["doors"][a.door] if "doors" in t else t
        bag = t["bag"]
        others = [e for e in (t.get("bags") or []) if e["path"] != bag["path"]]
        if a.bag_path:
            bag = next((e for e in (t.get("bags") or [t["bag"]]) if e["path"] == a.bag_path), bag)
            others = [e for e in (t.get("bags") or []) if e["path"] != bag["path"]]
        W.BAG_BODY = bag["path"]
        Twb = W.T_world_base(s); Tbw = np.linalg.inv(Twb)
        bag_b = (Tbw @ np.r_[W.phys_pos(s, bag["path"])[:3], 1])[:3]
        phi = math.atan2(bag_b[1], bag_b[0])
        global TARGET_B
        TARGET_B = bag_b if others else None             # 구역에 다른 봉투가 있을 때만 덩어리 나눔 (하나면 예전과 똑같음)
        s.run_code("import builtins\nbuiltins._clg_look_q = " + repr([phi] + list(np.radians(LOOK_J26_DEG))) + "\nprint('ok')")
        PC.set_state(s, "scan_attach")
        backend = s.attach(arm_root="/World/arm_amr", bag_prim=bag["path"])      # 관측 자세 + 바퀴 브레이크
        attached = True
        arm = W.Arm(s)
        cam = IsaacObservationSource(s, ReplicatorMaskProvider(target_label="trash_bag"), cfg=GraspSystemConfig(), obstacle_prims=[])
        # 시점 이동 검사용: 벽·문·장애물 (팀원 코드 그대로) + Tray 바구니 (자기 차체·받침대는 W.BODY_OBST 가 항상 포함)
        code = (PC.ENV_BOXES_CODE.replace("__BXY__", repr([float(Twb[0, 3]), float(Twb[1, 3])])).replace("__NEAR__", str(PC.ENV_NEAR_M))
                .replace("__WMH__", str(PC.WALL_MIN_HEIGHT_M)).replace("__TH__", str(PC.WALL_BACK_THICK_M)))
        W.OBST[:] = []
        for lo, hi, _k in json.loads(PC.at(s.run_code(code))):
            C = np.array([[x, y, z, 1] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
            Cb = (Tbw @ C.T).T[:, :3]
            W.OBST.append((Cb.min(0), Cb.max(0)))
        basket = W.find_tray(s, str(ROOT), None)
        M = np.array(basket["M"]).T
        lo_l, hi_l = np.array(basket["lo_l"] if "lo_l" in basket else basket["lo"]), np.array(basket["hi_l"] if "hi_l" in basket else basket["hi"])
        C = np.array([[x, y, z, 1] for x in (lo_l[0], hi_l[0]) for y in (lo_l[1], hi_l[1]) for z in (lo_l[2], hi_l[2])])
        Cb = (Tbw @ M @ C.T).T[:, :3]
        W.BASKET_OBST[:] = [(Cb.min(0) - W.BASKET_MARGIN, Cb.max(0) + W.BASKET_MARGIN)]
        PC.set_state(s, "scan_views")
        P, names = scan(s, backend, arm, cam, out)
        np.save(out / "surface_points_base.npy", P)
        if len(P) < MIN_POINTS:
            res["message"] = f"봉투 점 부족 ({len(P)} < {MIN_POINTS})"
        else:
            # 팀원처럼 찍은 점군을 뷰포트에 표시 (대기=노랑, 좌=초록, 우=파랑). 표시는 다음 촬영·Stop 때 지워짐
            W.draw_cloud(s, Twb, CLOUDS)
            Pw = (Twb @ np.c_[P, np.ones(len(P))].T).T[:, :3]
            Ps = voxel(Pw, SEND_VOXEL_M)
            payload = {"door": a.door, "bag_name": bag["name"], "bag_path": bag["path"], "views": names,
                       "n_raw": int(len(P)), "pts_world": np.round(Ps, 4).tolist(), "t": time.time()}
            s.run_code("import builtins, numpy as np\nbuiltins._pc_scan = " + repr(payload)
                       + "\nbuiltins._pc_scan['pts_world'] = np.array(builtins._pc_scan['pts_world'], dtype=float)\nprint('ok')")
            ok = True
            res.update(ok=True, views=names, n_raw=int(len(P)), n_sent=int(len(Ps)),
                       z_range=[float(P[:, 2].min()), float(P[:, 2].max())], message="점군 넘김")
            print(f"[scan] 점군 {len(P)} → 월드 1 cm 복셀 {len(Ps)}점 Isaac 으로 (시점 {names})", flush=True)
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        res["message"] = f"촬영 오류: {e}"
    if attached:
        try:
            s.run_code(PC.RELEASE_CODE)          # 팀원 팔 제어·브레이크 해제 → 우리 nav_pick_bag 이 팔을 잡음
        except Exception as e:  # noqa: BLE001
            print(f"[scan] 제어 해제 실패: {e}", flush=True)
    PC.set_state(s, "scan_done", True, res)
    json.dump(res, open(out / "scan.json", "w"), indent=1, ensure_ascii=False)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
