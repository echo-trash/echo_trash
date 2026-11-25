#!/usr/bin/env bash
# 순수 ROS 2 터미널(개인 노트북 또는 GPU PC의 ROS 전용 창) 네트워크 설정 스크립트
# 사용법:
#   source scripts/ros_net_env.sh <ROS_DOMAIN_ID> [SUBNET_PREFIX] [--no-ros-source]

if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
    echo "[오류] 'source scripts/ros_net_env.sh <DOMAIN_ID>' 형태로 실행해야 현재 터미널에 적용됩니다."
    exit 1
fi

DOMAIN_ID="${1:-124}"
SUBNET_PREFIX="10.10.0."
NO_ROS_SOURCE=false

for arg in "${@:2}"; do
    if [[ "$arg" == "--no-ros-source" ]]; then
        NO_ROS_SOURCE=true
    else
        SUBNET_PREFIX="$arg"
    fi
done

# 1. 순수 ROS 2 실행 시에는 Isaac Sim(Python 3.11) 브리지 경로가 섞이지 않도록 제거
if [[ "$NO_ROS_SOURCE" == false && -n "${LD_LIBRARY_PATH:-}" ]]; then
    CLEAN_LD=$(echo "$LD_LIBRARY_PATH" | tr ':' '\n' | grep -v "isaacsim" | paste -sd ':' -)
    export LD_LIBRARY_PATH="$CLEAN_LD"
fi

# 2. 시스템 ROS 2 환경 로드 (--no-ros-source가 아닐 때만)
if [[ "$NO_ROS_SOURCE" == false ]]; then
    if [[ -f /opt/ros/jazzy/setup.bash ]]; then
        source /opt/ros/jazzy/setup.bash
    elif [[ -f /opt/ros/humble/setup.bash ]]; then
        source /opt/ros/humble/setup.bash
    fi
fi

# 3. 지정한 서브넷 접두어와 일치하는 로컬 IPv4 주소 탐색 (FastDDS Jazzy 표준 <dds> 구조)
MATCHED_IP=$(ip -4 -o addr show | awk '{print $4}' | cut -d/ -f1 | grep "^${SUBNET_PREFIX}" | head -n 1)

if [[ -z "$MATCHED_IP" ]]; then
    echo "[경고] 현재 PC에서 '${SUBNET_PREFIX}*' 대역의 IP를 찾지 못했습니다."
    echo "       현재 활성 IP 목록: $(ip -4 -o addr show scope global | awk '{print $2":"$4}' | tr '\n' ' ')"
    export ROS_DOMAIN_ID="${DOMAIN_ID}"
    export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
    unset FASTRTPS_DEFAULT_PROFILES_FILE
else
    PROFILE_PATH="/tmp/fastdds_echo_trash_${MATCHED_IP}.xml"
    cat > "${PROFILE_PATH}" <<EOF
<?xml version="1.0" encoding="UTF-8" ?>
<dds xmlns="http://www.eprosima.com/XMLSchemas/fastRTPS_Profiles">
  <profiles>
    <transport_descriptors>
      <transport_descriptor>
        <transport_id>wired_udp</transport_id>
        <type>UDPv4</type>
        <sendBufferSize>9216000</sendBufferSize>
        <receiveBufferSize>9216000</receiveBufferSize>
        <interfaceWhiteList>
          <address>127.0.0.1</address>
          <address>${MATCHED_IP}</address>
        </interfaceWhiteList>
      </transport_descriptor>
    </transport_descriptors>
    <participant profile_name="wired_only" is_default_profile="true">
      <rtps>
        <userTransports>
          <transport_id>wired_udp</transport_id>
        </userTransports>
        <useBuiltinTransports>false</useBuiltinTransports>
      </rtps>
    </participant>
  </profiles>
</dds>
EOF

    export ROS_DOMAIN_ID="${DOMAIN_ID}"
    export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
    export FASTRTPS_DEFAULT_PROFILES_FILE="${PROFILE_PATH}"
    unset ROS_LOCALHOST_ONLY

    echo "[Echo Trash 네트워크 설정 완료]"
    echo "  - ROS_DOMAIN_ID : ${ROS_DOMAIN_ID}"
    echo "  - 바인딩 유선 IP: ${MATCHED_IP} (Wi-Fi 간섭 차단됨)"
    echo "  - FastDDS 프로필: ${PROFILE_PATH}"
fi
