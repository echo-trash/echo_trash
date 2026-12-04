#!/usr/bin/env python3
"""로봇·씬 USD 안의 NVIDIA 에셋 서버(인터넷) 참조 → 저장소 안 로컬 사본으로 바꿈 (12-04, 오프라인 PC 실행용)

왜 필요?
  - build_robot.py / build_tray_amr.py 가 RTX LiDAR(RPLIDAR S2E)를 만들면, USD 에는 NVIDIA S3 주소가 그대로 박힘.
  - 인터넷이 없는 PC 에서는 LiDAR 가 안 불러와져 /scan 이 안 나옴 → Nav2 AMCL 위치를 못 잡아 주행 불가.
  - 그래서 LiDAR USD(와 하위 파일)를 assets/third_party/nvidia_isaac_sensors/ 에 복사해 두고, 참조를 상대 경로로 바꿈.
  - 씬 바닥 격자 텍스처(Environments/Grid)도 같은 방식: assets/third_party/nvidia_isaac_environments/ (없으면 무늬만 빠짐).
  - 로봇 USD 를 build_*.py 로 다시 만들면 S3 주소가 다시 들어가므로 → 그 뒤에 이 스크립트를 한 번 더 실행.

실행 (저장소 루트, pxr 가 있는 Isaac 파이썬):
  ~/isaacsim/python.sh scripts/localize_isaac_assets.py            # 기본 로봇 USD 4개 + 씬 USD 4개
  ~/isaacsim/python.sh scripts/localize_isaac_assets.py --check    # 바꾸지 않고 남은 인터넷 참조만 출력
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

from pxr import Sdf, UsdUtils

ROOT = Path(__file__).resolve().parents[1]
# NVIDIA 에셋 서버의 Sensors 폴더 ↔ 저장소 안 로컬 사본 (폴더 구조 그대로 → 사본 안의 상대 참조 ../configurations 도 유지)
REMOTE_ROOT = "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.1/Isaac/"
LOCAL_DIRS = {                                                     # 서버 폴더 → 저장소 안 사본
    "Sensors/": ROOT / "assets/third_party/nvidia_isaac_sensors",           # LiDAR (RPLIDAR S2E)
    "Environments/": ROOT / "assets/third_party/nvidia_isaac_environments", # 바닥 격자 텍스처
}
DEFAULT_USDS = (
    "assets/robot/mobile_manipulator/mobile_manipulator_m0609c.usd",   # 최종 Arm AMR (M0609)
    "assets/robot/tray_amr/tray_amr.usd",                              # Tray AMR
    "assets/robot/mobile_manipulator/mobile_manipulator.usd",          # 예전 후보 (M1013)
    "assets/robot/mobile_manipulator/mobile_manipulator_m1013.usd",
    "assets/scenes/changro_map/changro_map.usd",                       # 기본 맵 (복도 + 현관문 3개)
    "assets/scenes/corridor_env/corridor_env.usd",
    "map/corridor_env.usd",
    "second_floor/corridor_env.usd",
)


def localize(usd: Path, check_only: bool) -> int:
    layer = Sdf.Layer.FindOrOpen(str(usd))
    changed = []

    def remap(path: str) -> str:
        if not path.startswith(REMOTE_ROOT):
            return path
        rest = path[len(REMOTE_ROOT):]
        top = next((k for k in LOCAL_DIRS if rest.startswith(k)), None)
        if top is None:
            print(f"  [경고] 로컬 사본 폴더가 정해지지 않은 서버 경로 → 그대로 둠: {rest}")
            return path
        local = LOCAL_DIRS[top] / rest[len(top):]
        if not local.exists():
            print(f"  [경고] 로컬 사본 없음 → 그대로 둠: {local}")
            return path
        rel = os.path.relpath(local, usd.parent)      # 로봇 USD 기준 상대 경로 → 어느 PC·폴더에서도 같음
        changed.append((path, rel))
        return path if check_only else rel

    UsdUtils.ModifyAssetPaths(layer, remap)
    for old, new in sorted(set(changed)):
        print(f"  {'(남음) ' if check_only else ''}{old[len(REMOTE_ROOT):]}  →  {new}")
    if changed and not check_only:
        layer.Save()
    return len(set(changed))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("usds", nargs="*", default=list(DEFAULT_USDS))
    ap.add_argument("--check", action="store_true", help="바꾸지 않고 남은 인터넷 참조만 출력")
    a = ap.parse_args()
    for u in a.usds:
        p = (ROOT / u).resolve()
        print(f"[{u}]")
        n = localize(p, a.check)
        print(f"  → {'남은 인터넷 참조' if a.check else '바꾼 참조'} {n}개")


if __name__ == "__main__":
    main()
