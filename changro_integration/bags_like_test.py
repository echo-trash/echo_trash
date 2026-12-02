#!/usr/bin/env python3
"""복도 봉투 3개(/World/test_bags/*)를 changro 벽 앞 점군 파지 시험 때와 같은 봉투 설정으로 바꿈.

시험 봉투 (closed_loop_grasp isaac_adapter.setup_default_scene 과 같음):
  - 같은 원본 모델(m1013_20l_lift_snapshot.usd TiedBagModel), **균일 스케일**로 0.24 × 0.24 × 0.36 m 안에 맞춤
    (jhk 기본: 0.27 × 0.27 × 0.45 m 비균일 스케일)
  - 질량 2.5 kg (jhk 기본 5 kg)
  - 유연 접촉 재질 (강성 5000 N/m, 감쇠 150, 마찰 0.8 → 쥐면 최대 ~4 cm 눌림)
봉투 바닥 중심 위치(xy)는 그대로, 바닥 위 1 cm 에 다시 놓음. nav_bag_target.json 의 center·size 도 갱신 (원격 + 로컬).
Stop 상태에서 바꾸고 다시 Play (로봇은 시작 자리로) → 미션 시작 전에 실행.
isaac_proxy.py 는 장면을 새로 만들 때(nav_spawn_bag 직후) 자동으로 적용함.

사용: python3 changro_integration/bags_like_test.py [--no-restart]
"""
import argparse
import base64
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(Path(__file__).resolve().parent))   # 같은 폴더의 closed_loop_grasp
import make_bags_soft  # noqa: E402
from closed_loop_grasp.isaac_adapter import IsaacRemoteSession  # noqa: E402

TARGET_REL = "assets/robot/mobile_manipulator/test_results/nav_bag_target.json"
FIT = (0.24, 0.24, 0.36)
# 12-02: 질량은 환경변수 ECHO_BAG_KG 로 바꿀 수 있음 (20 L 기준 시험 = 5). 크기 0.24×0.24×0.36 m ≈ 20 L 그대로
MASS = float(__import__("os").environ.get("ECHO_BAG_KG") or 2.5)

CODE = r"""
import json, numpy as np, omni.usd, omni.timeline
from pathlib import Path
from pxr import Usd, UsdGeom, UsdPhysics, Gf
omni.timeline.get_timeline_interface().stop()
st = omni.usd.get_context().get_stage()
root = st.GetPrimAtPath("/World/test_bags")
bc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default"])
done = {}
for r in (root.GetChildren() if root.IsValid() else []):
    b = st.GetPrimAtPath(str(r.GetPath()) + "/TiedBagModel")
    if not b.IsValid():
        continue
    bc.Clear(); w0 = bc.ComputeWorldBound(b).ComputeAlignedRange()
    cxy = [0.5 * (w0.GetMin()[i] + w0.GetMax()[i]) for i in (0, 1)]
    xf = UsdGeom.Xformable(r); xf.ClearXformOpOrder()
    t_op = xf.AddTranslateOp(); s_op = xf.AddScaleOp(); s_op.Set(Gf.Vec3f(1, 1, 1)); t_op.Set(Gf.Vec3d(0, 0, 0))
    bc.Clear(); r0 = bc.ComputeWorldBound(b).ComputeAlignedRange()
    s0 = [max(1e-4, r0.GetMax()[i] - r0.GetMin()[i]) for i in range(3)]
    u = min(__FX__ / s0[0], __FY__ / s0[1], __FZ__ / s0[2])          # 균일 스케일 (Stop 리셋 크래시 방지)
    s_op.Set(Gf.Vec3f(u, u, u))
    bc.Clear(); r1 = bc.ComputeWorldBound(b).ComputeAlignedRange()
    c1 = [0.5 * (r1.GetMin()[i] + r1.GetMax()[i]) for i in range(3)]
    t_op.Set(Gf.Vec3d(cxy[0] - c1[0], cxy[1] - c1[1], 0.01 - r1.GetMin()[2]))
    UsdPhysics.MassAPI.Apply(b).CreateMassAttr().Set(__MASS__)
    bc.Clear(); r2 = bc.ComputeWorldBound(b).ComputeAlignedRange()
    sz = [r2.GetMax()[i] - r2.GetMin()[i] for i in range(3)]
    done[str(b.GetPath())] = {"center": [cxy[0], cxy[1], 0.01 + sz[2] / 2], "size": sz}
tp = Path(__TJ__)
if tp.is_file():
    t = json.loads(tp.read_text(encoding="utf-8"))
    for d in (t.get("doors") or {}).values():
        for e in [d["bag"]] + list(d.get("bags") or []):      # 12-02: 구역 안 봉투 전부
            g = done.get(e["path"])
            if g:
                e["center"] = [round(v, 4) for v in g["center"]]; e["size"] = [round(v, 4) for v in g["size"]]
    tp.write_text(json.dumps(t, indent=1, ensure_ascii=False), encoding="utf-8")
print("@@" + json.dumps(done))
"""


def apply(s, remote_root=__import__("os").environ.get("ECHO_REMOTE_ROOT", "/home/rokey/echo_trash_jhk_pc"), local_root=str(HERE.parent)) -> dict:
    code = (CODE.replace("__FX__", str(FIT[0])).replace("__FY__", str(FIT[1])).replace("__FZ__", str(FIT[2]))
            .replace("__MASS__", str(MASS)).replace("__TJ__", repr(remote_root + "/" + TARGET_REL)))
    out = s.run_code(code)
    done = json.loads(next(l for l in out.splitlines() if l.startswith("@@"))[2:])
    soft = make_bags_soft.apply(s)
    # 원격 target json → 로컬 (미션이 로컬에서 읽음)
    o = s.run_code(f"import base64; from pathlib import Path; p = Path({remote_root + '/' + TARGET_REL!r}); "
                   "print('@@' + (base64.b64encode(p.read_bytes()).decode() if p.is_file() else ''))")
    b64 = next(l for l in o.splitlines() if l.startswith("@@"))[2:]
    if b64:
        dst = Path(local_root) / TARGET_REL
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(base64.b64decode(b64))
    return {"bags": done, "soft": soft}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="10.10.0.1")
    ap.add_argument("--port", type=int, default=8226)
    ap.add_argument("--no-restart", action="store_true")
    a = ap.parse_args()
    s = IsaacRemoteSession(host=a.host, port=a.port, timeout=90)
    r = apply(s)
    for p, g in r["bags"].items():
        print(f"[bags] {p}: 크기 {[round(v, 3) for v in g['size']]} m, 중심 {[round(v, 3) for v in g['center']]}, 질량 {MASS} kg")
    print(f"[bags] 유연 재질: {r['soft']}")
    if not a.no_restart:
        s.run_code("import omni.timeline; omni.timeline.get_timeline_interface().play(); print('play')"); time.sleep(3)
        print("[bags] Play (로봇은 시작 자리)")
