# Echo Trash — ROS 2 Bag 기반 실환경 GT 벤치마크 가이드 & 분석

> 작성일: 2026-12-03  
> 관련 코드:
> - `assets/robot/mobile_manipulator/demo_bag_pick/wrist_cam_ros.py`
> - `src/echo_trash_perception/echo_trash_perception/tools/live_frame_capturer.py`
> - `src/echo_trash_perception/echo_trash_perception/tools/eval_live_samples.py`

---

## 1. 워크플로우 요약 (녹화 1회 → 오프라인 배속 GT 캡처 → 정량/시각화 벤치마크)

### ① 통합 테스트 중 ROS 2 Bag 녹화 (MCAP zstd 압축 권장)
`wrist_cam_ros.py`가 세션 레이어에서 씬의 4클래스(`trash_bag`, `fire_extinguisher`, `parcel_box`, `bicycle`)에 `SemanticsAPI`를 자동 부착하고, 기존 손목 D455 RenderProduct에서 `instance_seg` + `instance_seg_labels`를 병렬 발행합니다.

```bash
ros2 bag record -s mcap --compression-mode file --compression-format zstd \
  -o bags/live_scenario_01 \
  /arm_robot/wrist_camera/rgb/image_raw \
  /arm_robot/wrist_camera/instance_seg \
  /arm_robot/wrist_camera/instance_seg_labels
```

### ② 오프라인 배속 재생 + GT 동시 캡처 (Isaac Sim 종료 상태에서도 가능)
```bash
# 터미널 1: 배속 재생 (2~5배속 권장, 재생 중 Space 로 일시정지 가능)
ros2 bag play bags/live_scenario_01 --rate 3.0

# 터미널 2: RGB + 픽셀 GT 동시 캡처 노드
python3 src/echo_trash_perception/echo_trash_perception/tools/live_frame_capturer.py \
  --session live_gt_01
```
- `[g]`: 실시간 GT 마스크 오버레이 토글 (저장 전 GT 정확도 육안 확인)
- `[Space]` / `[s]`: 현재 프레임의 **RGB(`images/`, `raw/`) + 인스턴스 마스크(`masks/*.npy`) + 어노테이션(`annotations/*.json`) + `splits.json`** 동시 저장
- `[1~3]`: `door1`~`door3` 태그 / `[4]`: `grasp` / `[0]`: `corridor` / `[a]`: 자동 캡처 토글

### ③ 정량 평가(F1/IoU) + 시각화 그리드 생성
- 저장된 폴더는 `datasets/wrist_v2/`와 동일한 포맷이므로 `benchmark_runner.py`(정량 F1/Precision/Recall/Mask IoU)와 `eval_live_samples.py`(4모델 나란히 시각화 그리드 + 원시 JSON)를 모두 바로 실행할 수 있습니다.

---

## 2. 이 작업 방식의 한계와 대처 방안

| # | 한계 (Limitation) | 원인 | 대처 방안 (Mitigation) |
| :-: | :--- | :--- | :--- |
| 1 | **시뮬레이션 GT 의존성 (Sim-to-Real 한계)** | Isaac Sim `SemanticsAPI`가 부착된 USD 오브젝트만 픽셀 GT 생성 가능. 실물 로봇 카메라에는 자동 GT가 없음. | 시뮬레이션 단계에서는 100% 픽셀 정확 GT로 신속히 모델 개선하고, 실물 전환 시에는 1군 모델의 Pseudo-Label + 소규모 수동 검수(Human-in-the-loop)로 실물 평가셋 구축. |
| 2 | **고배속 재생 시 타임스탬프 어긋남 / 드랍** | `ros2 bag play --rate 5.0` 이상에서 OpenCV GUI 루프(30ms)가 밀리면 RGB와 `instance_seg` 매칭이 깨질 수 있음. | `live_frame_capturer.py`에 `MAX_STAMP_DIFF_S = 0.25s` 가드 및 `gt_sync_dt_s` 기록 적용. **2~3배속 권장**, 정밀 프레임은 bag 재생을 `Space`로 일시정지한 뒤 캡처. |
| 3 | **복합 메시 오브젝트의 인스턴스 통합** | `CardboardBoxes_01`처럼 여러 박스가 하나의 USD 그룹으로 묶여 있으면 `instance_seg`가 1개 ID로 출력됨. | 개별 박스 단위 정밀 평가는 단일 에셋을 개별 스폰하는 Replicator(`wrist_v2/v3`)에서 수행하고, 실환경 Bag 벤치마크에서는 핵심 타깃(`trash_bag`) + 장애물 클래스 단위 오탐률로 해석. |
| 4 | **ROS 2 Bag 저장 용량 증가** | `640×360` `32SC1` `instance_seg`는 비압축 시 프레임당 ~0.92 MB (15 Hz 기준 분당 ~800 MB). | `FRAME_SKIP = 3` 유지 + **`-s mcap --compression-mode file --compression-format zstd`** 옵션 사용 시 ID 맵 특성상 10~20배 이상 압축됨. |

---

## 3. 발표자료용 보강 요소 분석 (추천 슬라이드 구성)

1. **Data-Centric AI 문제 해결 스토리 (`v1 → v2 → v3`)**
   - 단순 정확도 나열보다 **"합성 테스트셋 1등(YOLO11n 94.5%)이 실제 통합 테스트 프레임에서는 갈색 현관문·노란 점선 오탐으로 무너지는 것을 시각화 검증으로 발견 → 실환경 배경·조명·점선 반영(`v3`)으로 해결"** 서사가 심사·발표에서 압도적으로 설득력이 높음.
2. **동일 실프레임 Before / After 시각화 카드 (3장 핵심 장면)**
   - ① 갈색 현관문 (`003_door1`) — `parcel_box` 오탐 해소
   - ② 초근접 파지 + 노란 점선 (`016_door2`, `017_door2`) — 점선 22개 오탐 폭주 해소 및 근접 봉투 검출
   - ③ 원거리 자전거 + 소화기 (`008_door2`) — 복합 장애물 분리 검출
3. **ID(합성 테스트셋) vs OOD(실제 통합 테스트 Bag GT) 2축 비교표 & 파레토 차트**
   - X축: 추론 속도(FPS) / 모델 크기(MB), Y축: **실환경 Bag GT `trash_bag` F1 & 오탐(FP) 수**
   - 경량 CNN(`YOLO11n/v8n/26n`, 6 MB, 120+ FPS) vs Transformer(`RF-DETR-Nano`, 127 MB, 67 FPS, OOD 강건성)의 구조적 트레이드오프와 최종 배포 모델 선정 근거 제시.
4. **파이프라인 자동화 & E2E 실기 정량 지표**
   - `ros2 bag` 1회 녹화 → 오프라인 배속 GT 추출 → 다중 모델 자동 벤치마크 흐름도
   - 실제 E2E 파지 오차(`pos_err 1.2~2.9 cm`), 적재 성공률(`in_basket=True`), `vision_model` 단일 인자 교체 구조.
