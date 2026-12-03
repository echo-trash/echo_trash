# 시뮬레이션 · 호출 UI 모듈 (`isaac_sim/`, `ui/`) — 기능 아키텍처 & 의사결정 문서

> **대상 경로**: `isaac_sim/nav2_test/` (시뮬레이터 전용), `ui/call_button_ui.py` (주민 호출 앱), `assets/` (USD 씬·로봇 에셋)

---

## 1. 모듈 역할 및 책임 경계

실제 로봇 배포 시 제외되는 **시뮬레이션 환경 준비·센서 브리지·촬영 뷰 계층(`isaac_sim/`)**과, 로봇 내부 스택과 완전히 분리된 **주민 호출 클라이언트(`ui/`)**를 독립 관리합니다.

- **시뮬레이션 전용 (`isaac_sim/nav2_test/`)**:
  - `scene_prepare.py`: Isaac Sim 소켓(`8226`) 연결·`ROS_DOMAIN_ID` 확인, Nav2 중복 검사, 씬 초기화(`setup_scene.py`, `nav_spawn_bag.py`), 손목 카메라 ROS 발행(`wrist_cam_ros.py`) 및 촬영 분할 화면 설정
  - `recording_views.py`: 발표·시연 녹화용 2분할 뷰포트(좌: 천장 정사영 `/OmniverseKit_Top`, 우: AMR 추적 `/World/EchoRecordingFollow` + 팔 동작 디바운스 줌인)
  - `arm_load_monitor.py`: 파지 중 관절 오차·토크·그리퍼 힘 실시간 모니터링 (`monitor:=true`)
- **사용자 호출 UI (`ui/call_button_ui.py`)**:
  - 101호 / 102호 / 103호 호출 버튼 및 종료 버튼 제공 → `/echo_trash/call_room` (`std_msgs/Int32`) 발행 전용

---

## 2. 기능 및 연동 플로우차트

```mermaid
flowchart LR
    LAUNCH["echo_trash.launch.py"] -->|"① 선행 실행 (실패 시 중단)"| PREP["scene_prepare.py\n(씬·로봇·봉투·Play·손목카메라)"]
    PREP -->|"Isaac 소켓 8226"| ISAAC["NVIDIA Isaac Sim 5.1\n(changro_map + Arm/Tray AMR)"]
    PREP --> REC["recording_views.py\n(좌: 천장 뷰 / 우: AMR 추적 뷰)"]
    ISAAC -->|"OmniGraph ROS 2 Bridge"| TOPICS["/arm_robot/wrist_camera/*\n/arm_robot/scan, odom, tf\n/tray_robot/scan, odom, tf"]
    UI["ui/call_button_ui.py\n(101/102/103호 호출 GUI)"] -->|"/echo_trash/call_room"| MIS["mission_runner"]
```

---

## 3. 설계 진화 & 의사결정 기록 (ADR)

| # | 문제 / 한계 | 근거 | 최종 결정 | 개선 결과 |
| :-: | :--- | :--- | :--- | :--- |
| **ADR-S1** | 회색 복도 벽과 빨간 봉투 구역 표시가 초기 인식 모델의 오인식(FP)을 유발 | 커밋 `e94b9e7`, `d928ef0` | **`changro_map` 벽면 흰색 통일(`0.82`) + 아파트 천장·다운라이트 추가 + 노란 점선 구역 마커 적용** | 실환경 유사도 향상 및 오인식 감소 |
| **ADR-S2** | Arm AMR 홈 자세에서 손목 카메라가 뒤/아래를 보거나 플랜지 50mm 오프셋으로 그리퍼 정렬 오차 발생 | 커밋 `5dca4c6` | **홈 자세 `[0,-55,135,0,10,180]°` 정면 수평화 + OnRobot 2FGP20 플랜지·볼트 중앙 정렬(`Y=0.000m`)** | 스캔 시야 확보 및 기구학 모델 일치 |
| **ADR-S3** | 촬영용 AMR 추적 카메라가 주행 진동(`0.075 rad/s`)에 반응해 위아래로 출렁이고, 2회차 실행 시 만료된 USD session 접근으로 분할 뷰가 깨짐 | 커밋 `b1217a0`, `378e9fa` | **관절 속도 `0.18 rad/s + 0.25s` 디바운스, 유지 `4.5s`, Z축 감쇠 `1.1s`, `session.expired` 예외 보호 적용** | 흔들림 없는 발표 녹화 화면 및 반복 실행 안정성 확보 |
