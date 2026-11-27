#!/usr/bin/env bash
# MSI / Isaac Sim PC에서 외부 공식 그리퍼 에셋을 내려받는 스크립트
# - OnRobot/onrobot-isaacsim (RG6, 2FG14 공식 SimReady USD)
# - ros-industrial/robotiq (Robotiq 3-Finger URDF & 메쉬)
# 참고: Robotiq 2F-140은 Isaac Sim 내장 ASSETS_ROOT에서 자동 로드됩니다.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
EXT_DIR="${REPO_ROOT}/assets/robot/external"

mkdir -p "${EXT_DIR}"

echo "============================================================"
echo "[1/2] OnRobot 공식 Isaac Sim 에셋 다운로드 (RG6, 2FG14)"
echo "============================================================"
ONROBOT_DIR="${EXT_DIR}/onrobot-isaacsim"
if [[ -d "${ONROBOT_DIR}/.git" ]]; then
    echo "-> 이미 존재합니다: ${ONROBOT_DIR} (업데이트 건너뜀)"
else
    git clone --depth 1 --filter=blob:none --sparse \
        https://github.com/OnRobot/onrobot-isaacsim.git "${ONROBOT_DIR}"
    git -C "${ONROBOT_DIR}" sparse-checkout set \
        assets/onrobot_rg6 \
        assets/onrobot_2fg14
    echo "-> 다운로드 완료: ${ONROBOT_DIR}"
fi

echo ""
echo "============================================================"
echo "[2/2] Robotiq 3-Finger URDF 및 메쉬 다운로드"
echo "============================================================"
ROBOTIQ_3F_DIR="${EXT_DIR}/robotiq_3f_ros"
if [[ -d "${ROBOTIQ_3F_DIR}/.git" ]]; then
    echo "-> 이미 존재합니다: ${ROBOTIQ_3F_DIR} (업데이트 건너뜀)"
else
    git clone --depth 1 --branch kinetic-devel --filter=blob:none --sparse \
        https://github.com/ros-industrial/robotiq.git "${ROBOTIQ_3F_DIR}"
    git -C "${ROBOTIQ_3F_DIR}" sparse-checkout set \
        robotiq_3f_gripper_visualization
    echo "-> 다운로드 완료: ${ROBOTIQ_3F_DIR}"
fi

echo ""
echo "[완료] 모든 외부 그리퍼 에셋이 준비되었습니다: ${EXT_DIR}"
