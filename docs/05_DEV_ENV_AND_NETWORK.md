# 05. Development Environment & Multi-PC Network Guide

본 프로젝트는 **Isaac Sim 전담 고사양 머신**과 **개인 개발 노트북**을 분리해 연결하며, **ROS 2 통신용 유선망**과 **인터넷용 Wi-Fi**를 동시에 사용합니다.

---

## 1. 현장(팀 모임) 네트워크 구성도

```mermaid
flowchart LR
    subgraph PAIR_A["페어 A (단위 개발용 DOMAIN_ID 예: 11)"]
        MSI1["MSI 노트북 #1 (Isaac Sim)<br>RTX 5080 / 64GB<br>유선: 10.10.0.1 + Wi-Fi"]
        LAP1["개인 노트북 #1 (ROS 2)<br>유선: 10.10.0.3 + Wi-Fi"]
    end

    subgraph PAIR_B["페어 B (단위 개발용 DOMAIN_ID 예: 12)"]
        MSI2["MSI 노트북 #2 (Isaac Sim)<br>RTX 5080 / 64GB<br>유선: 10.10.0.2 + Wi-Fi"]
        LAP2["개인 노트북 #2 (ROS 2)<br>유선: 10.10.0.4 + Wi-Fi"]
    end

    SW["기가비트 유선 스위치 허브<br>(10.10.0.0/24 - FastDDS 전용)"]
    MSI1 --- SW
    LAP1 --- SW
    MSI2 --- SW
    LAP2 --- SW
```

- **평소 파트별 및 2인 페어 중간 통합 (`06`·`07` 문서 연동)**:
  - **페어 A (`10.10.0.1` ↔ `10.10.0.3`, 예: `DOMAIN_ID=11`)**: **Part 1 + Part 2 (월드·기동 그룹)** — 복도 씬 및 2대 로봇 주행·도킹·트레이 센서 루프 결합
  - **페어 B (`10.10.0.2` ↔ `10.10.0.4`, 예: `DOMAIN_ID=12`)**: **Part 3 + Part 4 (비전·매니퓰레이션 그룹)** — 정지 상태 카메라 3D 인식 및 로봇팔 파지·트레이 적재 결합
  - 서로 다른 `ROS_DOMAIN_ID`를 사용하여 `/tf`, `/clock`, `/cmd_vel` 간섭 없이 두 페어가 동시에 독립 실험합니다.
- **통합 테스트**: 스위치에 물린 PC들의 `ROS_DOMAIN_ID`만 같은 번호(예: `99`)로 맞추면 케이블 변경 없이 즉시 4인 노드가 하나로 연결됩니다.

---

## 2. 필수 설정: 유선망 + Wi-Fi 동시 사용 시 FastDDS 고정

유선 스위치(`10.10.0.x`)와 인터넷용 Wi-Fi를 동시에 켜두면, ROS 2(FastDDS)가 Wi-Fi 쪽으로 토픽 탐색/영상 패킷을 보내려다 **토픽 목록만 보이고 카메라 영상이나 라이다 데이터가 안 들어오는 문제**가 자주 발생합니다.

모든 터미널(Isaac Sim 실행 터미널 포함)에서 아래 스크립트 한 줄만 실행하면 현재 PC의 유선 IP를 자동으로 찾아 FastDDS가 유선 랜만 사용하도록 고정해 줍니다.

```bash
# 사용법: source scripts/ros_net_env.sh <ROS_DOMAIN_ID> [IP_대역_접두어(기본값: 10.10.0.)]

# 예시 1) 현장 스위치망(10.10.0.x)에서 DOMAIN_ID 11번으로 세팅
source scripts/ros_net_env.sh 11

# 예시 2) 집 공유기망(예: 192.168.219.x)에서 DOMAIN_ID 11번으로 세팅
source scripts/ros_net_env.sh 11 192.168.219.
```

> **주의 (Isaac Sim 실행 PC)**: Isaac Sim 실행용 터미널에서는 내장 `isaacsim.ros2.bridge`와의 라이브러리 충돌을 피하기 위해 `/opt/ros/.../setup.bash`를 먼저 `source` 하지 않은 깨끗한 터미널에서 `source scripts/ros_net_env.sh <ID> --no-ros-source` 옵션을 쓰거나 기존 `isaac_ros` 실행 규칙과 함께 사용하세요.

---

## 3. 개인 노트북 ↔ Isaac Sim 머신(MSI / 집 데스크탑) 원격 작업 방식

개인 노트북에서 Isaac Sim 머신을 다루는 2가지 표준 방식입니다.

### ① SSH 원격 접속 (VS Code Remote-SSH / 터미널)
- 개인 노트북 `~/.ssh/config`에 등록해 두면 현장의 MSI 노트북과 집의 데스크탑을 동일한 감각으로 열 수 있습니다.
  ```sshconfig
  Host isaac-msi1
      HostName 10.10.0.1
      User <msi_계정명>

  Host isaac-home
      HostName 10.10.0.1        # 직결 시 10.10.0.1 / 공유기 사용 시 데스크탑 LAN IP
      User jsb
  ```

### ② VS Code Isaac Sim 익스텐션 (`Run Remotely`)
1. **Isaac Sim 머신(MSI 또는 집 데스크탑)**:
   - Isaac Sim 상단 메뉴 `Window` → `Extensions`에서 **`isaacsim.code_editor.vscode`** (`VS Code Link` / Script Editor 연동 익스텐션) 활성화 (기본 포트 TCP `8226`).
2. **개인 노트북 VS Code**:
   - `ISAAC SIM VS CODE EDITION` 익스텐션 설치 후 워크스페이스 설정(`.vscode/settings.json` — 개인 로컬 전용, `.gitignore` 처리됨)에 대상 Isaac Sim 머신 IP(`10.10.0.1` 등)와 포트(`8226`)를 지정하면 노트북에서 짠 스크립트를 원격 Isaac Sim Stage 안으로 즉시 전송 실행(`Ctrl+Enter` / `Run in Isaac Sim`)할 수 있습니다.

---

## 4. 리드용 재택 환경 세팅 (집 데스크탑 = MSI 대용)

집에서도 현장(`노트북 10.10.0.3 ↔ MSI 10.10.0.1`)과 똑같은 형태로 작업하는 두 가지 방법입니다.

### 옵션 A. 랜선 1개로 데스크탑-노트북 직결 (현장과 IP 100% 동일 · 가장 추천)
데스크탑에 유선 랜(`eno1`)과 내장 Wi-Fi(`wlp9s0`)가 모두 있으므로 현장 구조를 그대로 복제할 수 있습니다.
1. **인터넷 연결**: 데스크탑과 개인 노트북 모두 **집 Wi-Fi**에 연결합니다.
2. **유선 직결**: 데스크탑 `eno1` 포트와 개인 노트북 유선 포트를 랜선 하나로 직접 연결(또는 소형 스위치 연결)합니다.
3. **고정 IP 프로필 추가 (Ubuntu 네트워크 설정 → 유선 → IPv4 수동)**:
   - **집 데스크탑**: IP `10.10.0.1`, 넷마스크 `255.255.255.0`, **게이트웨이 비워둠(중요: 비워두어야 인터넷이 Wi-Fi로 정상 작동함)**
   - **개인 노트북**: 현장에서 쓰던 `10.10.0.3` 프로필 그대로 사용 (게이트웨이 비워둠)
4. **장점**: 노트북의 SSH 설정, VS Code `10.10.0.1` 타겟 설정, `source scripts/ros_net_env.sh 11` 명령어를 **집과 현장에서 단 한 글자도 바꿀 필요 없이 그대로** 쓸 수 있습니다.

### 옵션 B. 집 공유기 망 그대로 사용 (케이블 변경 없음)
1. 데스크탑은 현재 공유기 유선(`192.168.219.x`) 유지, 노트북도 같은 공유기(유선 또는 Wi-Fi)에 연결합니다.
2. 양쪽 터미널에서 `source scripts/ros_net_env.sh 11 192.168.219.`로 대역만 맞춰 실행합니다.
