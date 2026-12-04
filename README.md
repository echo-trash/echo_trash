# Echo Trash (가제)

NVIDIA Isaac Sim + ROS 2 기반 **아파트 방문 하이브리드 쓰레기 수거 2대 협업 로봇(`Arm AMR` + `Tray AMR`)** 프로젝트입니다.

> **처음 실행하는 사람은** [`docs/run_guide/README.md`](docs/run_guide/README.md) 부터 — 환경 구성 → 맵 → AMR → 주행 → 인식 → 모델 → 파지 → 미션·엘리베이터 → 전체 실행 순서로 파트별 정리돼 있습니다.

## 1. 디렉터리 구조 및 파트별 작업 구역

Git 충돌을 방지하기 위해 **자신이 맡은 파트 폴더 안의 파일만 수정**하는 것을 원칙으로 합니다.

```text
echo_trash/
├── AGENTS.md                        # AI 에이전트 공통 가이드 (자동 로드됨)
├── docs/                            # 프로젝트 기획·시스템 명세·회의 시트·인터페이스(ICD)
│   ├── 00_KICKOFF_AGENDA.md         # 킥오프 회의 진행 및 결정 체크시트
│   ├── 01_BR_DRAFT.md               # 비즈니스/서비스 기획서 (BR)
│   ├── 02_SR_DRAFT.md               # 시스템 요구사항 명세 및 상위 상태 흐름도 (SR)
│   ├── 03_MASTER_PLAN_WBS.md        # 일정표(~12/4) 및 4인 역할 분담 (WBS)
│   ├── 04_ICD_TEMPLATE.md           # 파트 간 ROS 2 토픽/서비스/좌표계 약속 (ICD)
│   ├── 05_DEV_ENV_AND_NETWORK.md    # 스위치망(10.10.0.x + Wi-Fi) 및 원격 연동 가이드
│   ├── 06_MODULE_ARCHITECTURE.md    # 파트별 경계·입출력 배선 및 단계별 통합 플로우차트
│   └── 07_EXECUTION_PLAN_AND_CRITICAL_PATH.md # 사전 조사·페어 분담·크리티컬 패스 실행 계획서
├── scripts/
│   └── ros_net_env.sh               # 유선 IP 자동 고정(FastDDS) + ROS_DOMAIN_ID 설정 스크립트
├── assets/                          # [Part 1 담당] 로봇/복도/장애물/쓰레기봉투 3D 에셋
├── isaac_sim/                       # [Part 1 담당] Isaac Sim 월드 실행 및 센서/스폰 브리지
└── src/                             # ROS 2 패키지 소스 (colcon build 대상)
    ├── common_interfaces/           # [공용 - 팀장 관리] 커스텀 메시지/서비스 정의
    ├── part2_nav_coordinator/       # [Part 2 담당] 복도 주행(Nav2) 및 전체 시나리오 제어
    ├── part3_perception/            # [Part 3 담당] 카메라 쓰레기봉투 인식 및 3D 좌표 계산
    └── part4_manipulation/          # [Part 4 담당] 로봇팔 파지·적재 및 트레이 하차 제어
```

## 2. AI 에이전트와 함께 작업 시작하기 (팀원 온보딩)

이 저장소를 클론한 뒤 AI 에이전트(Antigravity 등)로 폴더를 열면 루트의 `AGENTS.md`가 자동으로 적용됩니다. 첫 대화에서 아래와 같이 입력해 시작하세요:

> "나는 Part [번호] 담당이야. `AGENTS.md`와 `docs/` 문서를 읽고, 오늘 내가 해야 할 작업과 개념을 쉽게 설명해 주면서 내 작업 브랜치 세팅부터 도와줘."

## 3. Git 초보자를 위한 안전 수칙 3가지

1. **`main` 브랜치에서 직접 수정하지 않기**: 에이전트에게 *"내 파트용 작업 브랜치(`feat/part번호-기능명`) 먼저 만들어줘"*라고 요청하세요.
2. **내 파트 폴더만 수정하기**: 다른 팀원 폴더나 `common_interfaces`, `docs/04_ICD_TEMPLATE.md` 수정이 필요하면 먼저 팀장에게 공유해 주세요.
3. **강제 푸시 금지**: 충돌(Conflict) 메시지가 뜨면 당황해서 덮어쓰지 말고 AI 에이전트에게 현상을 물어보거나 팀장에게 화면을 공유해 주세요.
