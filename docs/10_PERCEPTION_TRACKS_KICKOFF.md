# 인식(Part 3) 착수 안내 — 2개 트랙 분배 필요

> **상태**: 착수 대기 (담당자 배정 필요) · 작성일 2026-11-30 · 작성 배경: `main`에 5단계 형태 기반 파지 플래너가 병합되어(`docs/08_GRASP_PLANNER_EVOLUTION.md`) 쓰레기 **형태 인식**이 본격적으로 필요해짐

## 1. 왜 지금 필요한가
- 파지 플래너(`assets/robot/mobile_manipulator/demo_bag_pick/`)는 봉투의 **표면 점군(`Nx3`, 단위 m, `base_link` 기준)**을 입력으로 받아 형태(`standing_pouch` / `lying_elongated` / `slumped_blob`)를 분류하고 파지 자세를 계산한다.
- 지금은 그 점군을 **Isaac Sim USD 메쉬에서 정답값으로** 뽑고 있다(`UsdMeshGeometryProvider`). 실제 파이프라인에서는 아래 흐름이 되어야 한다.

```
RGB-D 카메라 → (YOLO) 봉투 검출·마스크 → Depth로 3D 점군 → base_link 변환 → 파지 플래너
```

- `TargetGeometryProvider` 인터페이스는 이미 분리되어 있어 `PointCloudGeometryProvider`로 교체하면 플래너 코드는 거의 그대로 쓴다.

## 2. 두 트랙 (병렬 진행, 우선순위: A > B)

| | **트랙 A — 형태 계산 (우선)** | **트랙 B — YOLO 데이터셋 모델링** |
| :--- | :--- | :--- |
| 브랜치 | `feat/bag-shape-perception` | `feat/yolo-dataset-synth` |
| 목표 | 마스크 + Depth → `base_link` 점군 → 플래너 연동 | 다양한 쓰레기 외형 에셋 + 자동 라벨링 데이터셋 생성 |
| 작업 폴더 | `src/part3_perception/` | `assets/props/trash_synth_assets/` 확장, 데이터 생성 스크립트 |
| 담당자 | **미정** | **미정** |
| 서로의 의존 | 없음 (정답 마스크로 개발) | 없음 (마스크 + RGB-D 형식만 맞추면 됨) |

> 트랙 A는 YOLO가 없어도 시작한다. Isaac Sim이 주는 **정답 마스크(Replicator 인스턴스 세그멘테이션)**로 개발하고, 나중에 YOLO 마스크로 갈아끼운다.

### 트랙 A 단계
1. **RGB-D 캡처**: 같은 봉투를 여러 거리·각도에서 RGB, Depth, 정답 마스크, `CameraInfo`와 함께 저장 (이후 모든 테스트의 기준 데이터).
2. **Depth → 점군**: 마스크 영역을 `fx, fy, cx, cy`로 3D 복원 → TF로 `base_link` 변환 → 다운샘플(수백 점 규모).
3. **부분 점군 보정 (핵심 위험)**: 지금까지 검증은 메쉬 전체(360°) 점군 기준이다. 실제 카메라는 **앞면만** 보이므로 중심·Z-슬라이싱이 틀어질 수 있다. 같은 봉투에서 `전체 점군` vs `부분 점군`의 파지 결과를 비교하고, 필요하면 중심 보정 / 타원체 피팅 등을 추가한다.
4. **ROS 2 노드화**: ICD의 `/arm_robot/wrist_camera/rgb/image_raw`, `/arm_robot/wrist_camera/depth/image_rect_raw`, `/arm_robot/wrist_camera/camera_info`(손목 D455, 12-02 차체 전방 카메라 제거)를 입력으로 하는 노드.

**완료 기준(안)**: 부분 점군 입력으로도 격리 실험실(`demo_bag_physics_lab`) 기준 파지 성공률이 전체 점군 대비 크게 떨어지지 않을 것.

### 트랙 B 단계
1. **클래스 정의**: 봉투만 인식할지, 택배 상자 등 비수거 장애물도 구분할지 결정 (`docs/01_BR_DRAFT.md`의 장애물 시나리오 참고).
2. **Replicator 도메인 랜덤화**: 봉투 종류·색·크기·자세, 조명, 복도 배경, 카메라 거리 랜덤화.
3. **자동 라벨링 → YOLO 형식 내보내기** (바운딩 박스 + 세그멘테이션).
4. 최종 데모가 시뮬레이션이므로 실사 수준의 사실감보다 **다양성**을 우선한다. 기존 합성 에셋(라벨, 내부 아이템, 반투명 껍질)을 재사용한다.

## 3. 팀장 결정 필요: 인터페이스 (ICD 변경 가능성)

현재 `docs/04_ICD_TEMPLATE.md`의 흐름은 **점 하나(`PointStamped`)**만 전달한다 (`DetectTrash.srv` → `PickTrash.srv`).

- **점 하나로 충분한 곳**: Part 2의 주행·Pre-Stop 정차 (위치만 필요).
- **점 하나로 부족한 곳**: Part 4 파지. 파지에는 위치 외에 **접근/닫힘 방향, 폭, 높이, 형태 분류**가 필요하다. 점 하나는 위치뿐이라 다음 동작(파지)에 바로 쓸 수 없다.
- "인식 쪽에서 파지 점까지 계산해서 점 하나로 주는 방식"은 비추천: 파지 자세는 팔 도달 범위·그리퍼 폭·차체 충돌에 달려 있어 Part 4의 책임이고, 접근 방향·프리오픈 폭이 점 하나에는 담기지 않는다.

| 안 | 내용 | 모듈 독립성 | 비고 |
| :--- | :--- | :---: | :--- |
| **1 (권장)** | Part 2↔3의 `DetectTrash`는 **그대로(점 하나)**. Part 4가 정차 후 Part 3에 **형태 점군**을 직접 요청 (표준 `sensor_msgs/PointCloud2`, `arm_base_link` 기준, 수백 점으로 다운샘플) | 높음 (표준 타입, 플래너 로직은 Part 4에 유지) | ICD에 Part 3 → Part 4 인터페이스 1개 추가. 재탐색(`rescan`)이 잦으므로 서비스 또는 저주기 토픽 중 선택 필요 |
| 2 | Part 3이 점군 대신 **요약 형태 기술자**(중심, 박스 축·크기, 형태 분류, 높이별 단면 폭)를 전달 | 중간 | 메시지는 가볍지만 플래너 입력을 다시 정의해야 하고, 기술자 설계가 곧 플래너 로직 일부를 Part 3로 옮기는 셈 |
| 3 | 현행 유지 (점 하나만) | 높음 | Part 4가 형태를 알 수 없어 오늘의 형태 기반 플래너를 못 씀 |

**결정 전까지**: ICD 파일과 `src/common_interfaces/`는 수정하지 않는다. 트랙 A는 내부 함수(마스크 + Depth → 점군) 개발부터 시작하면 되므로 결정을 기다릴 필요가 없다.
- **전환 비용 메모**: 다운샘플된 점군(350~400점)은 약 `5 KB` 수준이라 유선망 통신 부하가 거의 없다. 또한 코드상 점군을 직접 읽는 곳은 `grasp_planner.py`의 `classify_and_extract_targets()` 한 곳뿐이므로, 우선 **안 1(점군 전달)**로 시작하더라도 필요 시 해당 함수만 Part 3으로 옮겨 **안 2(요약 기술자)**로 저비용 전환이 가능하다.

## 3-1. 착수 전 추가 검토 체크리스트 (5가지)
1. **카메라 장착 위치 및 화각 (CP-2 확인)**: `Arm AMR`에 달린 카메라가 **차체 전방 고정 카메라**인지, **손목(`realsense_d455`) 카메라**인지(또는 둘 중 무엇을 주/보조로 쓸지) 통일해야 한다. `1.4 m` Pre-Stop 스캔과 `0.55 m` 근접 파지 스캔 두 거리에서 봉투가 화면 밖으로 잘리지 않는지 먼저 확인 필요.
2. **YOLO 출력 타입 (`Bounding Box` vs `Instance Segmentation`)**: 트랙 A의 점군 복원이 깨끗하려면 단순 박스(`yolov8n.pt` — 배경 바닥/벽 픽셀 혼입)보다 **세그멘테이션 마스크(`yolov8n-seg.pt`)**가 훨씬 유리하다. 트랙 B 라벨링 시 세그멘테이션 폴리곤까지 함께 뽑도록 맞춘다.
3. **데이터셋·가중치 Git 용량 사고 방지 (`.gitignore`)**: 트랙 B에서 생성할 수천 장의 이미지·라벨과 학습 결과(`datasets/`, `runs/`, `*.pt`, `*.onnx`)가 Git에 커밋되지 않도록 작업 시작 즉시 `.gitignore`에 제외 규칙을 추가하고 대용량 파일은 외장/공유 폴더로 전달한다.
4. **Gate 4 일정 방어용 Baseline 스위치**: WBS상 `11/30~12/01` 1차 E2E 통합 때 트랙 B(YOLO 학습)가 아직 진행 중이더라도 트랙 A가 멈추지 않도록, **1단계 폴백 검출기(바닥 평면 제거 + 깊이 클러스터링 / 색상 분할 또는 시뮬레이터 마스크)** 스위치를 함께 유지한다.
5. **멀티 PC 카메라 토픽 대역폭 (`10~15 Hz`)**: 통합 시 `Replicator`가 `60 Hz` 풀프레임으로 손목 카메라 `rgb`·`depth`를 쏘면 시뮬레이터 FPS와 네트워크가 동시에 느려지므로, 발행 주기를 `10~15 Hz`, 해상도를 `640×480` 수준으로 맞춘다.

## 4. 내일 시작하는 방법
```bash
git fetch origin
git checkout feat/bag-shape-perception   # 트랙 A
# 또는
git checkout feat/yolo-dataset-synth     # 트랙 B
```
- 두 브랜치는 이 문서가 포함된 `main`에서 만들어져 있다.
- 작업을 시작할 때 각 브랜치에서 구체적인 계획서를 `docs/`에 추가해 달라고 에이전트에게 요청하면 된다.

## 5. 참고 파일
- 플래너 입력부: [target_geometry.py](../assets/robot/mobile_manipulator/demo_bag_pick/target_geometry.py) (`TargetGeometryProvider`, `PointCloudGeometryProvider`)
- 형태 분류·후보 생성: [grasp_planner.py](../assets/robot/mobile_manipulator/demo_bag_pick/grasp_planner.py)
- 개선 과정: [08_GRASP_PLANNER_EVOLUTION.md](08_GRASP_PLANNER_EVOLUTION.md)
- 물리 튜닝 실험실(점군 방식 파지 성공률 비교에 활용): `assets/robot/mobile_manipulator/demo_bag_physics_lab/` (`improve/trashbag-physics` 브랜치)
- 기존 합성 에셋: `assets/props/trash_synth_assets/`
