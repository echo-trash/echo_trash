# 시뮬레이션 · 호출 UI · 테스트 도구 (`isaac_sim/`, `echo_trash_ui`, `echo_trash_tools`)

> **대상 경로**: `isaac_sim/` (Standalone 런처·표준 브리지), `src/echo_trash_ui/` (`call_button_ui`), `src/echo_trash_tools/` (`webcam_publisher`), `assets/` (USD 씬·로봇 에셋)

---

## 1. 모듈 역할 및 책임 경계

실제 로봇 배포 시 제외되는 **시뮬레이션 런처·표준 브리지(`isaac_sim/`)**, 로봇 내부 스택과 분리된 **주민 호출 클라이언트(`echo_trash_ui`)**, Isaac Sim 없이 ROS 2 파이프라인을 테스트하는 **범용 유틸리티(`echo_trash_tools`)**를 독립 관리합니다.

- **시뮬레이션 전용 (`isaac_sim/`)**:
  - `run_echo_trash_sim.py`: Standalone / GUI 겸용 표준 런처 (시스템 Python 3.12 ROS 경로 자동 격리 + 내장 3.11 ROS 2 Jazzy 브리지 기동, TCP `8226` 불필요)
  - `ros2_arm_bridge.py`: Isaac Sim 내부 경량 ROS 2 브리지 (`JointState`·`contact_forces` 발행, `JointTrajectory`·`gripper_commands` 구독, `/sim/reset_scene` 서비스)
  - `nav2_test/recording_views.py`, `arm_load_monitor.py`: 발표 녹화 2분할 뷰포트 및 팔 부하 감시 *(기존 `scene_prepare.py`는 `backend:=legacy` 하위 호환)*
- **사용자 호출 UI (`src/echo_trash_ui/`)**:
  - `ros2 run echo_trash_ui call_button_ui` — 101/102/103호 호출 버튼 → `/echo_trash/call_room` (`std_msgs/Int32`) 발행 전용
- **범용 테스트 도구 (`src/echo_trash_tools/`)**:
  - `ros2 run echo_trash_tools webcam_publisher` — 웹캠(`/dev/video0`) 또는 정지 이미지를 Raw/Compressed RGB + 합성 Depth + CameraInfo + 정적 TF로 발행 (`-r __ns:=/arm_robot/wrist_camera` 한 줄 리매핑 지원)

---

## 2. 기능 및 연동 플로우차트

```mermaid
flowchart LR
    SIM_RUN["isaac_sim/run_echo_trash_sim.py\n(Standalone / GUI, 8226 없음)"] --> ISAAC["NVIDIA Isaac Sim 5.1\n(changro_map + Arm/Tray AMR)"]
    ISAAC --> BRIDGE["isaac_sim/ros2_arm_bridge.py\n+ OmniGraph ROS 2 Bridge"]
    BRIDGE -->|"표준 ROS 2 토픽·서비스"| TOPICS["/arm_robot/wrist_camera/*\n/arm_robot/joint_states, contact_forces\n/arm_robot/scan, odom, tf · /sim/reset_scene"]
    UI["echo_trash_ui\n(call_button_ui)"] -->|"/echo_trash/call_room"| MIS["mission_runner"]
    WEBCAM["echo_trash_tools\n(webcam_publisher)"] -.->|"로컬 테스트 시 대체"| TOPICS
```

---

## 3. 설계 진화 & 의사결정 기록 (ADR)

| # | 문제 / 한계 | 근거 | 최종 결정 | 개선 결과 |
| :-: | :--- | :--- | :--- | :--- |
| **ADR-S1** | 회색 복도 벽과 빨간 봉투 구역 표시가 초기 인식 모델의 오인식(FP)을 유발 | 커밋 `e94b9e7`, `d928ef0` | **`changro_map` 벽면 흰색 통일(`0.82`) + 아파트 천장·다운라이트 추가 + 노란 점선 구역 마커 적용** | 실환경 유사도 향상 및 오인식 감소 |
| **ADR-S2** | Arm AMR 홈 자세에서 손목 카메라가 뒤/아래를 보거나 플랜지 50mm 오프셋으로 그리퍼 정렬 오차 발생 | 커밋 `5dca4c6` | **홈 자세 `[0,-55,135,0,10,180]°` 정면 수평화 + OnRobot 2FGP20 플랜지·볼트 중앙 정렬(`Y=0.000m`)** | 스캔 시야 확보 및 기구학 모델 일치 |
| **ADR-S3** | 촬영용 AMR 추적 카메라가 주행 진동(`0.075 rad/s`)에 반응해 위아래로 출렁이고, 2회차 실행 시 만료된 USD session 접근으로 분할 뷰가 깨짐 | 커밋 `b1217a0`, `378e9fa` | **관절 속도 `0.18 rad/s + 0.25s` 디바운스, 유지 `4.5s`, Z축 감쇠 `1.1s`, `session.expired` 예외 보호 적용** | 흔들림 없는 발표 녹화 화면 및 반복 실행 안정성 확보 |
