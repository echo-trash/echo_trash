#!/usr/bin/env bash
# Echo Trash — PC마다 달라지는 값 모음 (템플릿)
#   cp scripts/echo_env.example.sh scripts/echo_env.local.sh   # local 파일은 git 에 안 올라감
#   값만 고친 뒤, 모든 터미널에서:  source scripts/echo_env.sh
# 여기 없는 값은 각 스크립트의 기본값을 씀. 자세한 설명: docs/run_guide/10_REMOTE_AND_CONFIG.md

# --- Isaac Sim 이 도는 PC ---
export ISAAC_PATH="$HOME/isaacsim"          # Isaac Sim 설치 폴더 (isaac-sim.sh, python.sh 가 있는 곳)
export ECHO_TRASH_ROOT="$HOME/echo_trash"   # 저장소 루트 (Isaac 안 스크립트가 이 경로로 파일을 찾음)

# --- Isaac 코드 소켓 (isaacsim.code_editor.vscode 익스텐션) ---
export ECHO_ISAAC_HOST="127.0.0.1"          # ROS 스택이 Isaac 과 같은 PC 면 127.0.0.1 (권장)
export ECHO_ISAAC_PORT="8226"               # 익스텐션 설정의 포트와 같게

# --- ROS 2 ---
export ROS_DOMAIN_ID="87"                   # Isaac 터미널과 ROS 터미널이 반드시 같아야 함
export ECHO_SUBNET="10.10.0."               # 여러 PC 를 유선으로 묶을 때 그 대역 (한 PC 면 상관없음)

# --- 인식 venv ---
export ECHO_YOLO_PY="$HOME/venvs/yolo/bin/python"   # torch + ultralytics + rfdetr 가 깔린 파이썬
