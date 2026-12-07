# Echo Trash — ROS 2 모듈화 및 구조 개선 계획

> **작성일**: 2026-12-02  
> **기준 커밋**: `main` (`41346a9`)  
> **상태**: 계획 수립 완료 (최신 통합 테스트 검증 후 순차 실행)

---

## 1. 배경 및 목표

현재 `main`의 통합 실행은 기능적으로 E2E 완주가 가능하나, 구조적으로 다음 세 가지 부채가 남아 있다.

1. **Part 번호 기반 잔존 구조**: `src/part2_nav_coordinator`, `src/part3_perception`, `src/part4_manipulation` 중 일부만 ROS 2 패키지이며, 실제 실행 노드는 `isaac_sim/nav2_test/`에 혼재되어 있다.
2. **YOLO 3중 분산 실행**:
   - `yolo_view.py` (rqt 디버그 오버레이)
   - `yolo_detect.py` (`/echo_trash/detect_trash` 호출마다 모델 재로드 후 월드 좌표 계산)
   - `nav_vision_bridge.py` (`/echo_trash/pick_and_load` 호출마다 `.npz` 경유로 모델 재로드 후 마스크/점군 추출)
3. **모듈 경계와 실행 계층 혼재**: 미션 FSM, 주행(Nav2 설정·편대 추종), 사용자 UI, 시뮬레이터 씬 초기화 스크립트가 하나의 디렉토리에 섞여 있다.

**핵심 원칙**:
- `AGENTS.md`의 Part 1~4 폴더 격리 규약은 폐기하고 **기능 모듈 단위**로 전환한다 (반영 완료).
- 신규 ROS 2 패키지는 수동 작성하지 않고 **반드시 `ros2 pkg create`로 생성**한 뒤 기존 코드를 이전·정리한다.
- **주행(Nav2 설정·추종)과 사용자 UI는 미션 ROS 2 패키지에 섞지 않고 별도로 분리 정리**한다.

---

## 2. 모듈별 책임 경계 (설계 확정)

### 2.1 YOLO 인지 통합 (`echo_trash_perception`)
- **상주형 단일 노드(`yolo_perception_node`)**: 기동 시 YOLOv8n-seg(`v9`) 모델을 **1회만 로드**해 메모리에 상주시킨다.
- **통일된 데이터 출력**: YOLO-Seg 추론 결과에서 `trash_bag` 클래스의 **마스크/bbox + 3D 점군(및 중심 월드좌표)**을 통일된 포맷으로 제공한다.
  - `mission_runner` 요청 시: 봉투 유무, 개수, 각 봉투의 월드 좌표 목록 반환
  - `manipulation` 요청 시: 지정 타겟(`target_xy_world`)에 매칭되는 봉투의 마스크·3D 점군 반환 (`.npz` 파일 브리지 단계적 제거)
- **선택적 디버그 출력**: `/echo_trash/yolo/image_annotated` 오버레이 이미지는 파라미터(`publish_debug_image:=true|false`)로 켜고 끌 수 있게 통합한다 (`yolo_view.py` 흡수).

### 2.2 미션 vs 조작 책임 경계
| 책임 항목 | 소속 모듈 | 이유 |
| :--- | :--- | :--- |
| 호출 큐, 호수 방문 순서, 다중 봉투 유무·개수·타겟 선택 | **`echo_trash_mission`** | 전체 서비스 시나리오 및 작업 상태 관리(FSM) |
| Nav2 주행, `REPOSITION` 실행, 재시도 횟수 판단, 대면 투입 전환 | **`echo_trash_mission`** + **주행 모듈** | 차체 이동 및 상위 복구 정책 |
| 2D PCA 파지 추정, M0609 IK/충돌 검증, `suggested_base_pose` 계산, 파지·적재 모션 제어 | **`echo_trash_manipulation`** | 특정 로봇팔 기구학·충돌 모델에 종속된 계산을 미션에서 격리 |

---

## 3. 목표 디렉토리·패키지 구조

### A. ROS 2 핵심 패키지 (`src/`, 모두 `ros2 pkg create`로 생성)
1. **`src/common_interfaces/`** *(기존 유지, `ament_cmake`)*
   - 공용 `.msg`, `.srv`, `.action` 인터페이스 정의
2. **`src/echo_trash_perception/`** *(신규 `ament_python`)*
   - 상주형 `yolo_perception_node` (탐지 서비스 + 옵션 디버그 이미지 토픽)
   - 기본 가중치(`v9`) 관리 및 클래스 필터(`trash_bag` 안전 가드 포함)
3. **`src/echo_trash_manipulation/`** *(신규 `ament_python`)*
   - `vision_pick` 파이프라인 (M1~M5: PCA, IK/충돌, M4 `suggested_base_pose` 계산, 힘 유지 제어)
   - `isaac_sim_adapter` (ROS 2 ↔ Isaac Sim 서비스/액션 브리지)
4. **`src/echo_trash_mission/`** *(신규 `ament_python`)*
   - `mission_runner` (호출 큐, 다중 봉투 상태 관리, 전체 미션 FSM)
   - 통합 실행 런치 (`echo_trash.launch.py`)

### B. 주행 및 사용자 UI (ROS 2 미션 패키지와 별도 분리)
- **주행 설정·추종 (`navigation/` 또는 별도 주행 패키지)**
  - `tray_follower.py`, `go_to_bag.py`
  - Nav2 파라미터(`nav2_params_omni.yaml`, `amcl_params.yaml`), 복도 맵(`maps/`), `nav2_dual.launch.py`, `nav2_dual.rviz`
- **사용자 호출 UI (`ui/` 등 별도 앱 디렉토리)**
  - `call_button_ui.py` (호출 버튼 GUI — `/echo_trash/call_room` 클라이언트, 로봇 내부 스택과 분리)

### C. 시뮬레이터 전용 잔류 (`isaac_sim/`, `assets/`)
- `scene_prepare.py`, `bag_tracker.py`, `arm_load_monitor.py`, USD 씬 및 로봇/봉투 에셋 (실물 로봇 배포 시 제외되는 시뮬레이션 전용 영역)

---

## 4. 단계별 실행 로드맵

1. **[우선 1] 최신 `main` (`41346a9`) 통합 테스트 검증**
   - MSI 환경에서 `echo_trash.launch.py pick:=vision_pick` 실기 검증 및 `ECHO_YOLO_PY` 호환 확인
2. **[우선 2] `ros2 pkg create` 기반 패키지 생성 및 코드 이전**
   - `echo_trash_perception` → `echo_trash_manipulation` → `echo_trash_mission` 순서로 생성·이전
   - `colcon build --symlink-install` 및 각 모듈 단독(Mock) → 통합 실행 검증
   - 구 `src/part2_nav_coordinator`, `src/part3_perception`, `src/part4_manipulation` 정리
3. **[우선 3] 주행 및 사용자 UI 분리 정리**
   - Nav2 설정/맵/`tray_follower`와 `call_button_ui`를 지정 경로로 분리 및 런치 경로 갱신
4. **[후순위 백로그] 문서 및 브랜치 정리**
   - 공용 문서(`docs/04_ICD_TEMPLATE.md`, `docs/06_MODULE_ARCHITECTURE.md`)를 모듈 기준으로 갱신
   - 원격/로컬 구버전 브랜치 정리 (발표·개발 과정 자료 활용이 끝난 뒤 진행)

---

## 5. 구조 개편 시 함께 분석·정리할 기술 백로그 (2026-12-03 기록)

> **착수 시점**: 모델 재학습(`wrist_v3`) 및 실환경 검증 완료 후, 코드 수정 전 **먼저 전체 구조 분석 → 개편 설계 계획 확정** 순서로 진행.

1. **불필요한 로봇팔 왕복 동작 제거 (상태 기반 제어 일원화)**
   - 현상: `vision_pick` 적재 완료(`q_obs`) → `isaac_sim_adapter`가 무조건 `_fold_home()` 호출 → 0.1초 뒤 `mission_runner`가 `recheck="more"`로 `DETECTING` 호출해 다시 스캔 자세로 펼침 → 빈 구역 확인 후 또 `_fold_home()` 호출.
   - 개선: `mission_runner`의 FSM 상태에 따라 **실제 주행(`Nav2`) 출발 직전(`_leave_door` / `REPOSITION`)에만 1회 홈 복귀**하도록 정리하고, 불필요한 중간 들림·접기 동작 제거.
2. **비효율적 통신 프로토콜 및 프로세스 경계 정리**
   - 현상: ROS 2 서비스(`isaac_sim_adapter`) → 외부 Python subprocess 매번 기동(모델 재로드 수 초 소요) → Isaac Sim 소켓(`8226`) 문자열 `exec` + 임시 `.npz` 파일 왕복 구조로 지연 및 디버깅 복잡도 증가.
   - 개선: 인식 모델 상주 노드화, ROS 2 Topic/Service/Action 기반 통신 경계 단순화, 중복 스크립트/경로 정리 방안 분석 후 적용.
3. **테스트·벤치마크 표준화 유지**
   - 모든 인식/통합 테스트는 **원본 입력(`raw/`) + 모델 오버레이 시각화 그리드(`grid_*.png`) + 원시 추론 JSON(`*.json`) + 요약 리포트(`*.md`)**를 기본 산출물로 생성.

