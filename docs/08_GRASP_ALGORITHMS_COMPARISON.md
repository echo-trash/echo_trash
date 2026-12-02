# Echo Trash — 쓰레기봉투 파지 알고리즘 3종 비교 및 통합 가이드

> **작성일**: 2026-12-02  
> **기준 브랜치**: `integrate/vision-pick-jhk` (`origin/jhkzzinzzinmak` + `src/part3_perception/vision_pick/`)  
> **관련 플로우차트**: [`docs/vision_pick_architecture_flow.drawio`](./vision_pick_architecture_flow.drawio)

---

## 1. 개요 및 ROS 2 ICD 통합 구조

본 프로젝트에서는 비정형 쓰레기봉투(20L, ~5 kg) 파지를 위해 3가지 알고리즘 계열을 개발·검증했으며, 모두 동일한 **ROS 2 ICD 어댑터 구조** 아래 `--pick` CLI 플래그 하나로 전환해 공정하게 비교·실행할 수 있습니다.

```text
[mission_runner.py / call_button_ui.py]
        │  ▲  순수 ROS 2 ICD (/echo_trash/detect_trash, /echo_trash/pick_and_load)
        ▼  │
[isaac_sim/nav2_test/isaac_sim_adapter.py]  ← --pick 옵션으로 파지 엔진 선택
        │
        ├─ --pick vision_pick (--vision) : 신규 Look-then-Move YOLO-Seg + 2D PCA (src/part3_perception/vision_pick/)
        ├─ --pick camera                 : 주말 3D PCA (grasp_planner.py) + 3-시점 카메라 점군 (pc_scan.py)
        ├─ --pick pointcloud             : changro 3-시점 표면 접촉면 분석 + pick_guard (changro_integration/pc_pick.py)
        └─ --pick classic                : 주말 3D PCA (grasp_planner.py) + USD 정답 메시 점군 (베이스라인)
```

---

## 2. 알고리즘 3종 핵심 비교표

| 비교 항목 | ① 3-시점 스캔 + 3D PCA (`--pick camera`) | ② `changro` 표면 접촉면 분석 (`--pick pointcloud`) | ③ 신규 2D PCA + YOLO-Seg (`--pick vision_pick`) |
|---|---|---|---|
| **핵심 파일** | `pc_scan.py` + `grasp_planner.py` + `pick_place_bags.py` | `changro_integration/pc_pick.py` + `wrist_surface_grasp.py` | `src/part3_perception/vision_pick/` (`perception_yolo`, `grasp_pose_estimator`, `motion_controller`, `nav_vision_bridge`) |
| **마스크 소스** | 현재 Replicator 정답 시맨틱 마스크 *(YOLO 교체 가능)* | 현재 Replicator 정답 시맨틱 마스크 *(YOLO 교체 가능)* | **실제 YOLO-Seg(v6)** (시뮬레이터 정답 미사용) |
| **관측(스캔) 방식** | **3-시점 이동 스캔** (`정면 대기 → 좌 → 우`, 벽 근접 시 고각 보완) | **3-시점 이동 스캔** (`정면 대기 → 좌 → 우`) | **단일 수직 상공 3프레임 Lock** *(옵션: `pitch_rescan` 경사 재스캔)* |
| **특징 추출 & 파지점 계산** | 3D 점군 형태 분류(`서있음`/`누움`) → 높이별 슬라이스 **2D PCA 최소 폭 축** 산출 | 상단 20%(매듭) 제외 → 높이 슬라이스 × **각도 격자 전수 탐색** → 폭·높이·중심·**양쪽 접촉면 관측(`seen`)** 점수화 + `fit_pads()` | 차체 3D Self-Body 필터 → Base XY 투영 **2D PCA / `minAreaRect`**로 단축 `yaw`·폭·윗면 높이 산출 → 3프레임 중앙값 융합 |
| **접근 각도 & IK 탐색** | 대각선 포함 **30~50개 다중 Pitch(`38°~86°`) + Yaw(`±45°`) 후보** | 상위 3개 후보 IK + `fit_pads()` 패드 형상 피팅 | **3단계 계층형 완화** (`수직 90°` → `거리 연동 Pitch 76°~44° + PCA` → `수평 손가락 perp_out + Pitch`) |
| **충돌 회피 범위** | 차체·2-박스 상판·바닥·2-박스 공구 OBB + **복도 벽/문 AABB(`ENV_BOXES`)** | 차체·바닥·바구니 + **복도 벽/문/장애물 AABB** + **`pick_guard` 실시간 접촉 정지** | 차체·2-박스 상판·바닥·2-박스 공구 OBB + **손목 D455(124×26×29 mm) OBB** |
| **IK 불가 시 대응** | 실패 시 `need_reposition` 반환 → `mission_runner` `REPOSITION` 연동 | `pick_guard` 정지/실패 시 `need_reposition` → `mission_runner` `REPOSITION` 연동 | **Track A**: 제자리 경사/수평손가락 완화로 해결<br>**Track B**: M4 도넛 반경 재배치 *(기존 `REPOSITION` 연동 예정)* |
| **파지 유지 & 적재** | 하강 후 닫기 → 다중 경유 운반 → 바구니 빈 칸 격자 투입 | 선형 하강·파지 → 1축 회전 → 바구니 투입 → 홈 접기 | 촉각 조기 종료(`12 N`) → **힘 피드백 유지 제어(Closed-Loop Force Hold, `≥65 N`)** → 연속 `LIFT` → **고공 경유점(`q_carry`, `z≈1.11 m`)** → Arm 쪽 앞칸 경사 투입(`38°`) |
| **실험 기록·시각화** | `logs/pc_scan/<문>/scan.json` | 상태 로그(`_m13_state`) | 커밋 해시별 폴더에 **5종 PNG 리포트**(RGB+Mask/Depth/PCA, 기구학 XZ·XY+스코어카드, 촉각·높이 시계열, 파지 스냅샷) + `results.json` + 누적 `history.csv` 자동 저장 |

---

## 3. 알고리즘별 파지점 계산 원리 상세

### ① 3-시점 스캔 + 3D PCA (`--pick camera`, 주말 개발)
1. **3-시점 점군 융합 (`pc_scan.py`)**: 정면 관측 자세에서 1차 촬영 후, 봉투 좌·우(`±40~70°`, 고각 `50~74°`, 벽 근접 시 `82°` 고각 보완)로 팔을 이동해 3장을 합친 3D 표면 점군을 생성합니다.
2. **형태 분류 & 슬라이스 PCA (`grasp_planner.py`)**: 점군 높이와 가로/세로 비율로 `standing` / `lying_elongated`를 판별한 뒤, 여러 높이 슬라이스(`±4.5 cm`)마다 XY 공분산 고유벡터(2D PCA)로 최소 폭 방향(`u_close`)을 뽑습니다.
3. **다중 접근 후보 & 스윕 필터**: 추출된 타겟에 대해 대각선 `pitch`(`38°~86°`)와 `yaw` 오프셋을 조합한 30~50개 후보를 생성하고, 차체·바닥·벽/문(`ENV_BOXES`) 충돌을 Pre-IK 단계에서 필터링한 뒤 전신 IK 스코어가 가장 높은 안을 실행합니다.

### ② `changro` 표면 접촉면 분석 (`--pick pointcloud`)
1. **3-시점 점군 융합**: ①번과 동일한 3-시점(`home` + `left` + `right`) 촬영으로 봉투 앞·옆면 점군을 모읍니다.
2. **접촉면 관측 기반 격자 탐색 (`wrist_surface_grasp.py: analyze()`)**:
   - 상단 20%(매듭·목 부분)를 제외한 몸통 영역을 일정 높이 간격(`SLICE_M`)으로 자릅니다.
   - 각 슬라이스에서 닫힘 각도 `theta`를 격자로 전수 탐색하며, **닫힘축 양쪽 끝 2 cm 띠 안에 실제 관측된 표면 점이 있는지(`seen`)**를 점수에 반영합니다.
   - `폭 여유 + 선호 높이 + 양쪽 접촉면 관측(seen) - 중심 이탈` 점수로 정렬한 뒤, `fit_pads()`로 실제 2FGP20 곡면 패드와 점군의 정합을 맞춥니다.
3. **실시간 접촉 가드 (`pick_guard.py`)**: 파지 중 팔이 벽·문을 누르거나 차체가 끌리면 즉시 팔을 정지하고 후퇴 후 `need_reposition`을 요청합니다.

### ③ 신규 Look-then-Move 2D PCA + YOLO-Seg (`--pick vision_pick`)
1. **수직 상공 3프레임 관측 & Lock**:
   - `OBSERVE_REFINE` 수직 자세에서 손목 D455로 3프레임을 연속 촬영하고 **실제 YOLO-Seg(v6)** 마스크 + Depth Min-Z(`0.52 m`) 필터로 3D 점군을 추출합니다.
   - **3D Self-Body Filter**로 AMR 차체·범퍼 오탐 점군을 제거한 뒤, Base XY 평면 2D PCA / `minAreaRect`로 중심·단축 `yaw`·폭·윗면 높이를 추정하고 3프레임 중앙값으로 Lock합니다.
2. **3단계 계층형 접근각 완화 (`motion_controller.py`)**:
   - **Stage 1**: 수직 `90°` + PCA `yaw` (근거리 최우선, 봉투 밀림 최소)
   - **Stage 2**: 거리 연동 경사 Pitch(`76°→44°`) + PCA `yaw` (유효 리치 `0.75 m → 0.94 m` 확장, 평균 `12~15 ms` 내 해 도출)
   - **Stage 3**: 수평 손가락(`perp_out`) + 경사 Pitch(`72°→44°`) (낮은 봉투에서 기울어진 한쪽 손가락이 바닥에 닿는 현상 차단, 통과율 `20.8% → 87.5%`)
3. **촉각 하강 + 힘 피드백 유지 제어 + 고공 운반**:
   - 선형 하강 중 촉각 조기 종료(`12 N`) → 목표 파지력(`85 N`)까지 점진 닫기.
   - `LIFT`·`CARRY`·`DROP` 전 구간에서 `min(F_neg, F_pos) < 65 N`이면 자동으로 슬라이드를 `+2.5~3 mm`씩 추가 조여 봉투 미끄러짐 차단 (**실기 검증: 문2 `4.99 kg` 바구니 안착 및 복귀 완주**).
   - `LIFT` 후 정면 `j1`을 유지한 채 `z ≈ 1.11 m`(바구니 테두리 `0.83 m` 대비 `+28 cm` 상공) 경유점(`q_carry`)까지 먼저 상승한 뒤 회전·경사 투입(`38°`).

---

## 4. YOLO 모델 연동 호환성

- **③ `vision_pick`**: 처음부터 `YoloSegPerceptor`(YOLO-Seg v6/v2)가 기본 내장되어 있습니다.
- **① `camera` / ② `pointcloud`**: 현재 시뮬레이터 정답 시맨틱 마스크(`ReplicatorMaskProvider('trash_bag')`)를 사용하고 있으나, **마스크 제공자 클래스 1곳만 `YoloSegPerceptor`로 교체**하면 나머지 3-시점 스캔·특징 추출·파지 코드는 수정 없이 그대로 YOLO 기반으로 전환할 수 있습니다.

---

## 5. 장단점 요약 및 상황별 권장 기준

| 기준 | 강점 알고리즘 | 이유 |
|---|---|---|
| **파지 속도 & 시연 리듬** | **③ `vision_pick`** | 단일 상공 관측 + `12 ms` 계획으로 문당 `~24~30초` 완주 (3-시점 스캔 불필요) |
| **실물 카메라·비전 완성도** | **③ `vision_pick`** | 시뮬레이터 정답 마스크 없이 실제 YOLO-Seg + Depth + 힘 피드백 유지까지 풀 파이프라인 검증 |
| **벽에 딱 붙은 봉투 / 좁은 복도 안전성** | **① `camera` / ② `pointcloud`** | 복도 벽·문 AABB(`ENV_BOXES`) 사전 회피 및 `pick_guard` 실시간 접촉 정지 내장 |
| **비정형·눌린 봉투 측면 형상 정확도** | **① `camera` / ② `pointcloud`** | 좌·우 3-시점 스캔으로 뒷면·옆면 두께까지 직접 관측 (`vision_pick`은 단일 시점 가림 존재) |
| **알고리즘 디버깅·발표 자료 확보** | **③ `vision_pick`** | 커밋 해시별 폴더에 5종 리포트 이미지·시계열·IK 후보 스코어카드·CSV 자동 누적 |

### 향후 고도화 포인트 (`vision_pick` 기준)
1. **인접 장애물(빨간 소화기 등) 오탐 방어**: YOLO 다중 검출 시 정면 중앙(`base y ≈ 0`) 가중치 선택 + `pitch_rescan` 시 초기 Lock 대비 `15 cm` 공간 게이트 적용.
2. **`Min-Z` 완화 및 인공 노이즈 단위 테스트**: `Min-Z = 0.52 m` vs `0.25 m(클린)` vs `0.25 m(근거리 노이즈 주입)` 정량 비교.
3. **시뮬레이션 GT 평가 지표 자동화**: `pos_err_cm`(예측 vs GT), `bag_dz_cm`(인양 높이 GT), `bag_in_basket`(적재 GT)을 `results.json`/`history.csv`에 추가.
4. **Track B (`vertical_repos`) 연동**: IK 불가 거리 시 `mission_runner`의 기존 `REPOSITION`(`cmd_vel` + LiDAR 회피 + Tray 재도킹) 호출.

---

## 6. 통합 실행 명령어 레퍼런스 (`integrate/vision-pick-jhk`)

```bash
# 공통 환경 (MSI)
cd /home/rokey/echo_trash_vision
source /opt/ros/jazzy/setup.bash && source install/setup.bash
export FASTRTPS_DEFAULT_PROFILES_FILE=/home/rokey/.ros/fastdds_whitelist.xml
export ECHO_TRASH_ROOT=/home/rokey/echo_trash_vision
export ECHO_ISAAC_PORT=8226
export ROS_DOMAIN_ID=122

# ① 신규 2D PCA + YOLO-Seg (Track A-1: 초기 PCA 재사용)
python3 isaac_sim/nav2_test/run_full_scenario.py --doors 2 --no-elevator --pick vision_pick --vp-mode pitch_fallback --wrist-cam-view

# ② 신규 2D PCA + YOLO-Seg (Track A-2: 경사 재스캔)
python3 isaac_sim/nav2_test/run_full_scenario.py --doors 2 --no-elevator --pick vision_pick --vp-mode pitch_rescan --wrist-cam-view

# ③ 주말 3D PCA + 3-시점 카메라 점군
python3 isaac_sim/nav2_test/run_full_scenario.py --doors 2 --no-elevator --pick camera

# ④ changro 3-시점 표면 접촉면 분석 + pick_guard
python3 isaac_sim/nav2_test/run_full_scenario.py --doors 2 --no-elevator --pick pointcloud

# ⑤ 주말 3D PCA + USD 정답 메시 (베이스라인)
python3 isaac_sim/nav2_test/run_full_scenario.py --doors 2 --no-elevator --pick classic
```
