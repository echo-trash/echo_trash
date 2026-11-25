#!/usr/bin/env bash
# Isaac Sim 실행 머신(MSI 노트북 / 집 데스크탑) 전용 환경 설정 스크립트
# 사용법:
#   source scripts/isaac_sim_env.sh <ROS_DOMAIN_ID> [SUBNET_PREFIX] [ROS_DISTRO]
# 예시:
#   source scripts/isaac_sim_env.sh 11                       # 현장 MSI 노트북 (10.10.0.x)
#   source scripts/isaac_sim_env.sh 11 192.168.219.          # 집 데스크탑 (공유기망 사용 시)
# 실행 후 제공되는 명령어:
#   isaac_gui                      # Isaac Sim GUI 실행 (ROS 2 브리지 + FastDDS 적용)
#   isaac_python <스크립트.py>     # Isaac Sim Standalone 파이썬 실행

if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
    echo "[오류] 'source scripts/isaac_sim_env.sh <DOMAIN_ID>' 형태로 실행하세요."
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DOMAIN_ID="${1:-11}"
SUBNET_PREFIX="${2:-10.10.0.}"

# 1. Isaac Sim 설치 경로 자동 탐색 (환경변수 ISAAC_PATH로 수동 지정도 가능)
if [[ -z "${ISAAC_PATH:-}" ]]; then
    for candidate in "$HOME/isaacsim" "$HOME/isaac-sim" "/isaac-sim"; do
        if [[ -x "$candidate/isaac-sim.sh" ]]; then
            export ISAAC_PATH="$candidate"
            break
        fi
    done
fi

if [[ -z "${ISAAC_PATH:-}" || ! -x "${ISAAC_PATH}/python.sh" ]]; then
    echo "[오류] Isaac Sim 경로를 찾지 못했습니다. export ISAAC_PATH=/경로 지정 후 다시 실행하세요."
    return 1
fi

# 2. ROS 배포판 결정 (기본: 시스템 /opt/ros 기준 자동 감지, 없으면 jazzy)
if [[ -n "${3:-}" ]]; then
    TARGET_DISTRO="$3"
elif [[ -d /opt/ros/jazzy ]]; then
    TARGET_DISTRO="jazzy"
elif [[ -d /opt/ros/humble ]]; then
    TARGET_DISTRO="humble"
else
    TARGET_DISTRO="jazzy"
fi

BRIDGE_LIB="${ISAAC_PATH}/exts/isaacsim.ros2.bridge/${TARGET_DISTRO}/lib"
if [[ ! -d "$BRIDGE_LIB" ]]; then
    echo "[경고] ${BRIDGE_LIB} 경로가 없습니다. 설치된 브리지 버전을 확인하세요."
else
    export ROS_DISTRO="${TARGET_DISTRO}"
    export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
    export LD_LIBRARY_PATH="${BRIDGE_LIB}:${LD_LIBRARY_PATH:-}"
fi

# 3. SSH 원격 접속 시 로컬 모니터 DISPLAY / XAUTHORITY 자동 연결 (GUI Standalone 실행 지원)
if [[ -z "${DISPLAY:-}" ]]; then
    DETECTED_XORG=$(ps -u "$(id -u)" -o args= | grep -E "Xorg|Xwayland" | grep -v grep | head -n 1 || true)
    if [[ -f "/run/user/$(id -u)/gdm/Xauthority" ]]; then
        export XAUTHORITY="/run/user/$(id -u)/gdm/Xauthority"
    elif [[ -f "$HOME/.Xauthority" ]]; then
        export XAUTHORITY="$HOME/.Xauthority"
    fi
    for disp in ":1" ":0"; do
        if [[ -S "/tmp/.X11-unix/X${disp#:}" ]]; then
            export DISPLAY="$disp"
            break
        fi
    done
fi

# 4. 유선 네트워크 FastDDS 바인딩 적용 (시스템 /opt/ros source는 건너뜀)
source "${SCRIPT_DIR}/ros_net_env.sh" "${DOMAIN_ID}" "${SUBNET_PREFIX}" --no-ros-source

# 5. 편의 실행 함수 등록 (MSI 노트북 & 집 데스크탑 공통)
isaac_python() {
    "${ISAAC_PATH}/python.sh" "$@"
}

isaac_gui() {
    "${ISAAC_PATH}/isaac-sim.sh" "$@"
}

echo "[Isaac Sim 환경 준비 완료]"
echo "  - ISAAC_PATH  : ${ISAAC_PATH}"
echo "  - ROS_DISTRO  : ${ROS_DISTRO:-unset}"
echo "  - DISPLAY     : ${DISPLAY:-headless_only}"
echo "  - 실행 명령어 : isaac_gui  또는  isaac_python <script.py>"
