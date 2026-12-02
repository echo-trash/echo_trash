#!/usr/bin/env bash
# jhk 복도 수거 미션(Nav2 2대) + changro 점군 파지 통합 실행 — 원격 Isaac(10.10.0.1:8226)
#   ./changro_integration/run_pc_mission.sh                 # 장면 새로 → Nav2 → 문 3→2→1 점군 수거 → 복귀 → 엘리베이터(팔로 버튼) → B1 쓰레기장 투하 → 2층
#   ./changro_integration/run_pc_mission.sh --doors 1       # 문 1 만
#   ./changro_integration/run_pc_mission.sh --skip-setup    # 지금 장면(재생 중) 그대로
#   ./changro_integration/run_pc_mission.sh --no-elevator   # 수거·복귀까지만 (엘리베이터·B1 생략)
#   ./changro_integration/run_pc_mission.sh --skip-setup --elevator-only   # 수거 없이 엘리베이터 → B1 투하만
set -eo pipefail
cd "$(dirname "$0")/.."
source /opt/ros/jazzy/setup.bash
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-123}"      # 원격 Isaac 과 같은 값 (확인: 123)
export ECHO_PICK=pointcloud ECHO_ISAAC_PORT=${ECHO_ISAAC_PORT:-8226}
if ! (exec 3<>/dev/tcp/127.0.0.1/$ECHO_ISAAC_PORT) 2>/dev/null; then
  python3 changro_integration/isaac_proxy.py > /tmp/echo_isaac_proxy.log 2>&1 &
  sleep 1; echo "[run] 중계기 시작 (로그 /tmp/echo_isaac_proxy.log)"
fi
ARGS=()
for x in "$@"; do [ "$x" = "--with-elevator" ] || ARGS+=("$x"); done   # 엘리베이터·B1 은 기본 포함 (예전 옵션 무시)
python3 isaac_sim/nav2_test/run_full_scenario.py "${ARGS[@]}"
