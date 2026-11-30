# Part 3 트랙 A 개발 기록 — RGB-D 부분 점군 복원 및 파지 플래너 연동

- **브랜치**: `feat/bag-shape-perception`
- **기준 문서**: [10_PERCEPTION_TRACKS_KICKOFF.md](10_PERCEPTION_TRACKS_KICKOFF.md) (안 1: `sensor_msgs/PointCloud2` 다운샘플 점군 전달 확정)
- **관련 코드**:
  - 핵심 모듈: [depth_to_pointcloud.py](../src/part3_perception/depth_to_pointcloud.py)
  - 단독(Mock) 테스트: [test_depth_to_pointcloud.py](../src/part3_perception/test_depth_to_pointcloud.py)
  - GT vs 부분 점군 비교: [compare_gt_vs_partial.py](../src/part3_perception/compare_gt_vs_partial.py)

---

## 1. 1단계: 마스크 + Depth → `base_link` 3D 점군 변환 파이프라인

- **구현 내용** (`depth_to_pointcloud.py`, 순수 NumPy — ROS 2·Isaac Sim 공용):
  1. **마스크 경계 침식 (`MASK_ERODE_PX = 2`)**: 마스크 테두리에 뒤쪽 벽/바닥 깊이가 섞이는 Flying Pixel 유입 차단
  2. **핀홀 역투영**: `X = (u - cx) * Z / fx`, `Y = (v - cy) * Z / fy` (`camera_optical_frame`)
  3. **깊이 이상치 제거 (`MAD_SIGMA_THRESH = 2.5`)**: 중앙절대편차(MAD) 기반 잔여 아웃라이어 제거
  4. **좌표 변환 & 바닥 제거**: `T_base_cam` 적용 후 `z >= 0.025 m` (`FLOOR_MARGIN_M`)만 유지
  5. **복셀 다운샘플링**: `0.025 m` 격자, 최대 `400`점 (`target_geometry.py` 규격과 100% 일치)
- **단독(Mock) 검증 결과** (`test_depth_to_pointcloud.py`):
  - 배경 `2.8 m` Flying Pixel 오염 주입 조건에서 이상치 100% 제거, `230`점 복원, `X` 평균 오차 `< 1 mm` 통과.
  - ![Mock Depth to PointCloud](./images/perception_track_a/01_mock_depth_to_pc_preview.png)

---

## 2. 2단계: 360° 전체 점군(GT) vs 카메라 앞면 부분 점군 비교 (보정 전)

실제 [grasp_planner.py](../assets/robot/mobile_manipulator/demo_bag_pick/grasp_planner.py)의 `classify_and_extract_targets()`에 360° 전체 점군(GT)과 가상 Depth 카메라 Z-버퍼 앞면 부분 점군을 각각 입력해 비교했다.

### 정량 비교 (보정 전)

| 케이스 | GT 형태 | 부분 점군 형태 | 중심 오차 `dX` | GT 폭 | 부분 점군 폭 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **1. Standing Pouch (20L)** | `standing_pouch` | `standing_pouch` | **`-6.34 cm`** | `22.5 cm` | **`4.8 cm`** |
| **2. Lying Elongated** | `lying_elongated` | `lying_elongated` | `+1.36 cm` | `17.3 cm` | **`6.4 cm`** |
| **3. Slumped Blob** | `lying_elongated` | `lying_elongated` | `+8.89 cm` | `32.7 cm` | **`10.0 cm`** |

### 오차 발생의 근본 원인 2가지

1. **중심 편향 (`dX = -6.34 cm`) — 자기 가림(Self-Occlusion)에 의한 앞면 쏠림**:
   - 단일 RGB-D 카메라는 봉투의 **앞쪽 반구 표면**만 관측하고 뒷면은 점이 0개다.
   - `grasp_planner.py`가 슬라이스 점들의 산술 평균(`np.mean`)으로 파지 중심을 구하므로, 뒷면 점이 없는 만큼 중심이 실제 봉투 중심보다 **카메라 쪽으로 약 반지름의 절반(`~0.5R`)만큼 앞당겨진다.**
2. **폭 과소평가 (`22.5 cm → 4.8 cm`) — 앞면 껍질 두께를 최소 폭 축으로 오인**:
   - `grasp_planner.py`는 2D 슬라이스에서 PCA 최소 분산 축(`u_ax`)을 그리퍼 개폐 폭으로 사용한다.
   - 360° 전체 점군에서는 봉투의 실제 단축(`22.5 cm`)이 잡히지만, **앞면 반원 호(Arc)만 있는 부분 점군**에서는 카메라 시선 방향(`X`) 두께가 `4~6 cm`에 불과해 **PCA가 봉투 전체 폭이 아닌 '앞면 껍질 두께'를 최소 폭으로 오인**한다.

---

## 3. 3단계: 카메라 시선 기준 뒷면 대칭 복원 (`complete_partial_cloud_by_view_symmetry`)

- **설계 원칙**: Part 4 플래너(`grasp_planner.py`)를 수정하지 않고, 카메라 시선 방향(`T_base_cam`)을 아는 Part 3(`depth_to_pointcloud.py`)에서 앞면 부분 점군을 시선 방향 수평 적도면(`s_far`, 상위 95% 깊이) 기준으로 대칭 복원해 넘긴다.
- **정량 비교 (보정 전 vs 보정 후, 플래너 수정 0줄)**:

| 케이스 | GT 폭 | 보정 전 `dX` / 폭 | 보정 후 `dX` / 폭 | 형태 분류 |
| :--- | :---: | :---: | :---: | :---: |
| **1. Standing Pouch (20L)** | `22.5 cm` | `-6.34 cm` / `4.8 cm` | **`+1.91 cm` / `21.7 cm`** | `standing_pouch` (일치) |
| **2. Lying Elongated** | `17.3 cm` | `+1.36 cm` / `6.4 cm` | `+4.64 cm` / `11.0 cm` | `lying_elongated` (일치) |
| **3. Slumped Blob** | `32.7 cm` | `+8.89 cm` / `10.0 cm` | `+15.11 cm` / `18.0 cm` | `lying_elongated` (일치) |

- **결과 요약**: 주력 타겟인 **20L 서 있는 봉투**에서 중심 오차가 `-6.34 cm → +1.91 cm`로 70% 줄고, 추정 폭이 `4.8 cm → 21.7 cm`(GT `22.5 cm` 대비 오차 `0.8 cm`)로 복원됨.
  - ![Synthetic GT vs Partial](./images/perception_track_a/02_synthetic_gt_vs_partial.png)
- **추후 검토 사항 (비대칭 봉투 예외 — 기록)**:
  - 쓰레기가 덜 차서 찌그러졌거나 내부에 큰 강체 물건이 들어 있어 **전후 대칭이 아닌 봉투**는 단순 대칭 복원 시 깊이 분산이 크게 나타날 수 있음.
  - 추후 Isaac Sim 실제 봉투(Tier 1~3 물리 변형 봉투) 검증 단계에서 깊이 분산·비대칭도를 지표로 삼아 대칭 가중치/클램핑을 조절할지 확인 예정.

---

## 4. 4단계: 실제 Isaac Sim 4개 샘플 정량 평가 (2D 원 피팅 + 바닥 접지 복원 + 시선 분기)

- **원격 실행/캡처 도구**: [isaac_exec.py](../scripts/isaac_exec.py), [capture_isaac_samples.py](../src/part3_perception/capture_isaac_samples.py), [eval_isaac_samples.py](../src/part3_perception/eval_isaac_samples.py)
- **적용된 보정 알고리즘 (`depth_to_pointcloud.py`)**:
  1. **바닥 접지 높이 복원 (`extrude_ground_contact`)**: 수직 시점 등에서 `z_min > 0.085 m`로 아랫면이 가려져 보일 때 바닥(`z = 0.025 m`)까지 높이를 보완해 `standing_pouch` 오분류 해결.
  2. **시선 내림각 자동 분기 (`TOPDOWN_ELEV_DEG = 55°`)**: 수직 시점에서는 XY 윤곽이 이미 다 보이므로 수평 대칭 복원 자동 OFF.
  3. **2D 최소제곱 원 피팅 (`_fit_circle_2d_kasa`)**: 비스듬한 시점의 중간 몸통 슬라이스(높이 25~65%) 곡률로부터 실제 중심(`s_center`)과 반지름을 역산해 근접 원근 가림(120° 호) 오차를 크게 축소.

| 샘플 | GT 형태 | 보정 후 형태 | `dX` (보정 전 → 후) | 폭 (GT / 전 / 후) |
| :--- | :---: | :---: | :---: | :---: |
| **`bag20L_front_cam`** *(10.10.0.1)* | `standing_pouch` | `lying_elongated` | **`-10.98` → `-0.01 cm`** | `24.7` / `5.0` → **`21.2 cm`** |
| **`sample_standing_close`** *(10.10.0.2)* | `standing_pouch` | `standing_pouch` | **`-7.61` → `-2.77 cm`** | `21.2` / `9.1` → **`17.1 cm`** |
| **`sample_lying_oblique`** *(10.10.0.2)* | `lying_elongated` | `lying_elongated` | `-6.35` → `+7.80 cm` | `23.3` / `15.0` → `8.4 cm` |
| **`sample_standing_topdown`** *(10.10.0.2)* | `standing_pouch` | **`standing_pouch`** | **`+0.33` → `-0.38 cm`** | `21.2` / `17.9` → **`17.6 cm`** |

![Isaac Sim Real 4 Samples Evaluation](./images/perception_track_a/03_isaac_real_4samples_eval.png)

---

## 5. 5단계: 접근 거리·각도별 다중 시점 보간 (`PointCloudGeometryProvider`)

- **구현 모듈**: [pointcloud_geometry_provider.py](../src/part3_perception/pointcloud_geometry_provider.py) (`TargetGeometryProvider` 100% 호환 — `demo_bag_pick`에 바로 교체 가능)
- **핵심 보정**: 원거리 수평 시점(`1.4 m, 15°`)과 근접 고각 시점(`45° / 60° / 85°`)을 누적한 뒤, 고각 시점이 관측한 **상단부(z 상위 35%)의 정확한 XY 중심**을 기준면으로 삼아 하단 32% 파지 슬라이스의 뒷면을 대칭 보완.
- **실제 Isaac Sim 접근 시퀀스 정량 결과** (GT: `standing_pouch`, 폭 `21.2 cm`):

| 조합 | 점 개수 | 형태 분류 | `dX` | `dZ` | 추정 폭 (GT `21.2 cm`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **1. Far 1.4m (15°) 단독** | 307 | `standing_pouch` | `-2.82 cm` | `+0.58 cm` | `19.1 cm` |
| **2. Far 1.4m + Mid 0.85m (45°)** | 343 | `standing_pouch` | **`-1.25 cm`** | `+0.60 cm` | **`19.6 cm`** |
| **3. Far 1.4m + Close 0.60m (60°)** | 340 | `standing_pouch` | **`-1.49 cm`** | `+0.58 cm` | **`19.7 cm`** |
| **4. Far 1.4m + Close 0.75m (85°)** | 337 | `standing_pouch` | **`-1.85 cm`** | `+0.58 cm` | **`19.8 cm`** |

- **결론**: 로봇팔을 완전 90° 수직으로 들지 않아도 **`Far(1.4m) + 45°~60°` 2시점 조합만으로 `dX ≈ -1.2~1.5 cm`, `dZ ≈ +0.6 cm`, 폭 오차 `~1.5 cm`** 수준을 달성.

![Multi-view Approach Fusion](./images/perception_track_a/04_multiview_approach_fusion.png)

---

## 6. 다음 단계 (예정)
- [x] **3단계**: 앞면 부분 점군 대칭/두께 보정 알고리즘 추가 및 보정 전/후(`dX`, 폭) 정량 비교 기록
- [x] **4단계**: Isaac Sim 실제 카메라(`RGB + Depth + Replicator 마스크 + CameraInfo + TF`) 샘플 캡처 및 평가 시각화 저장
- [x] **5단계**: 접근 거리·각도별 다중 시점 보간(`PointCloudGeometryProvider`) 검증 완료 (`dX` `-1.25 cm`, 폭 오차 `1.6 cm`)
- [ ] **6단계**: 실제 Isaac Sim 물리 파지 테스트(`demo_bag_pick`에 `PointCloudGeometryProvider` 연결) 및 신규 쓰레기 에셋 검증
- [ ] **7단계**: `src/part3_perception/` ROS 2 노드화 (`sensor_msgs/PointCloud2` 발행)
