#!/usr/bin/env bash
# Isaac Sim 실행 머신(MSI 노트북 / 집 데스크탑) 전용 환경 설정 스크립트 (Python 3.11 전용)
# 주의: 이 스크립트를 source 한 터미널에서는 ros2 CLI(Python 3.12) 대신 isaac_gui / isaac_python 만 실행하세요!
#       ros2 topic echo 등은 반드시 별도의 새 터미널(또는 개인 노트북 터미널)에서 실행해야 합니다.

if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
    echo "[오류] 'source scripts/isaac_sim_env.sh <DOMAIN_ID>' 형태로 실행하세요."
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DOMAIN_ID="${1:-124}"
SUBNET_PREFIX="${2:-10.10.0.}"

# 1. 시스템 ROS 2(Python 3.12) 환경변수가 섞여 있으면 깨끗이 제거 (Python 3.11 충돌 방지)
unset PYTHONPATH AMENT_PREFIX_PATH CMAKE_PREFIX_PATH COLCON_PREFIX_PATH
if [[ -n "${LD_LIBRARY_PATH:-}" ]]; then
    CLEAN_LD=$(echo "$LD_LIBRARY_PATH" | tr ':' '\n' | grep -v "^/opt/ros/" | grep -v "isaacsim.ros2.bridge" | paste -sd ':' -)
    export LD_LIBRARY_PATH="$CLEAN_LD"
fi
if [[ -n "${PATH:-}" ]]; then
    CLEAN_PATH=$(echo "$PATH" | tr ':' '\n' | grep -v "^/opt/ros/" | paste -sd ':' -)
    export PATH="$CLEAN_PATH"
fi

# 2. Isaac Sim 설치 경로 자동 탐색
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

# 3. ROS 브리지 배포판 결정 (기본: jazzy)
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
export ROS_DISTRO="${TARGET_DISTRO}"
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export LD_LIBRARY_PATH="${BRIDGE_LIB}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# 4. SSH 원격 접속 시 로컬 모니터 DISPLAY / XAUTHORITY 자동 연결
if [[ -z "${DISPLAY:-}" ]]; then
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

# 5. 유선 네트워크 FastDDS 바인딩 적용 (시스템 /opt/ros source는 건너뜀)
source "${SCRIPT_DIR}/ros_net_env.sh" "${DOMAIN_ID}" "${SUBNET_PREFIX}" --no-ros-source

# 6. 편의 실행 함수 등록 + 실수로 ros2 실행 시 안내 가드
isaac_python() {
    "${ISAAC_PATH}/python.sh" "$@"
}

# 코드 소켓(isaacsim.code_editor.vscode) 확장을 항상 켜고 실행: 런치(scene_prepare)가 이 포트로 장면 준비 코드를 보냄.
#   새 PC 에서는 이 확장이 기본으로 꺼져 있음 → 안 켜면 "Isaac 코드 소켓 연결 실패" 로 런치가 첫 단계에서 멈춤.
#   포트 = ECHO_ISAAC_PORT (기본 8226, 런치 쪽 run_full_scenario.py 와 같은 값)
_isaac_socket_args() {
    echo "--enable isaacsim.code_editor.vscode --/exts/isaacsim.code_editor.vscode/port=${ECHO_ISAAC_PORT:-8226}"
}

isaac() {
    # shellcheck disable=SC2046
    "${ISAAC_PATH}/isaac-sim.sh" $(_isaac_socket_args) "$@"
}

isaac_gui() {
    # shellcheck disable=SC2046
    "${ISAAC_PATH}/isaac-sim.sh" $(_isaac_socket_args) "$@"
}

ros2() {
    echo "[주의] 현재 창은 Isaac Sim(Python 3.11) 전용 터미널이라 ros2(Python 3.12)를 실행하면 충돌합니다!"
    echo "       새 터미널(또는 개인 노트북 터미널)을 열어 'source scripts/ros_net_env.sh ${ROS_DOMAIN_ID}' 후 실행하세요."
    return 1
}

echo "[Isaac Sim 전용 터미널 준비 완료 (Python 3.11)]"
echo "  - ISAAC_PATH  : ${ISAAC_PATH}"
echo "  - ROS_DISTRO  : ${ROS_DISTRO}"
echo "  - DISPLAY     : ${DISPLAY:-headless_only}"
echo "  - 실행 명령어 : isaac (또는 isaac_gui) / isaac_python <script.py>"
echo "  - 코드 소켓   : 127.0.0.1:${ECHO_ISAAC_PORT:-8226} (isaacsim.code_editor.vscode 자동 활성)"
