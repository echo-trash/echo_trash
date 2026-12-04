#!/usr/bin/env bash
# Echo Trash 공통 환경 로더 — 모든 터미널(Isaac / ROS)에서 맨 먼저:  source scripts/echo_env.sh
#   scripts/echo_env.local.sh 가 있으면 그 값을, 없으면 echo_env.example.sh 의 기본값을 씀.
if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
    echo "[오류] 'source scripts/echo_env.sh' 로 실행하세요."; exit 1
fi
_ECHO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -f "${_ECHO_DIR}/echo_env.local.sh" ]]; then
    source "${_ECHO_DIR}/echo_env.local.sh"; _ECHO_SRC="echo_env.local.sh"
else
    source "${_ECHO_DIR}/echo_env.example.sh"; _ECHO_SRC="echo_env.example.sh (기본값 — 필요하면 echo_env.local.sh 로 복사해 수정)"
fi
echo "[echo_env] ${_ECHO_SRC}"
echo "  ROOT=${ECHO_TRASH_ROOT}  ISAAC_PATH=${ISAAC_PATH}"
echo "  Isaac 소켓=${ECHO_ISAAC_HOST}:${ECHO_ISAAC_PORT}  ROS_DOMAIN_ID=${ROS_DOMAIN_ID}  YOLO_PY=${ECHO_YOLO_PY}"
unset _ECHO_DIR _ECHO_SRC
