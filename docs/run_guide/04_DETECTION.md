# 04. 인식 (Detection) — 손목 D455 + 상주 인지 노드

## 1. 흐름

```text
Isaac 손목 D455 ──(wrist_cam_ros.py)──▶ /arm_robot/wrist_camera/{rgb/image_raw, depth/image_rect_raw, camera_info}
                                              │
                                              ▼
                     echo_trash_perception_node  ($ECHO_YOLO_PY 파이썬, GPU 모델 1회 로드)
                       ├─ Service /echo_trash/perception/infer (common_interfaces/srv/InferPerception)
                       │     mode=detect_3d       ← isaac_sim_adapter (/echo_trash/detect_trash 처리 중)
                       │     mode=segment_frames  ← vision_pick (파지용 마스크)
                       │     mode=infer_image     ← 단독 테스트
                       └─ Topic /echo_trash/yolo/image_annotated (bgr8, 5 Hz) → rqt_image_view (시연 화면)
```

- 클래스 4개: `trash_bag`, `parcel_box`, `fire_extinguisher`, `bicycle` (봉투 외 3개는 오인식 방지용)
- 기본 모델: **`prod` = `v3_rfdetr_nano`** (RF-DETR-Seg-Nano, FP16 64 MB), 신뢰도 임계값 **0.70**
- 3D 위치 계산: 마스크 → 양옆 그리퍼 손가락 구역 제외(가로 110/640) → 마스크 3 px 침식 → depth 역투영 → 월드 좌표, 윗면 편향 0.09 m 보정
- 손목 카메라는 Isaac 안에서 `wrist_cam_ros.py` 가 ROS 로 발행 (scene_prepare 가 `detect=yolo` 일 때 자동 설정)

## 2. 파일

| 파일 | 역할 |
|:---|:---|
| `src/echo_trash_perception/echo_trash_perception/nodes/perception_node.py` | 상주 인지 노드 |
| `.../perceptors/{base,factory,rfdetr_perceptor,yolo_perceptor}.py` | 백엔드 어댑터 (`.pth`/이름에 detr → RF-DETR, 그 외 YOLO) |
| `.../tools/test_perception_node.py` | Mock 카메라로 3모드 단독 검증 + 시각화 |
| `.../tools/eval_live_samples.py`, `live_frame_capturer.py` | 실시간 프레임 평가·수집 |
| `assets/robot/mobile_manipulator/demo_bag_pick/wrist_cam_ros.py` | Isaac 손목 카메라 ROS 발행 그래프 |
| `models/registry.yaml` | 모델 별칭 → 가중치 경로 ([05_MODELS.md](05_MODELS.md)) |

## 3. 전체 런치에서 고르는 법

| 런치 인자 | 의미 |
|:---|:---|
| `vision_model:=prod` (기본) | RF-DETR-Nano v3 |
| `vision_model:=v3_yolo11n` 등 | registry 별칭 또는 `.pt/.pth` 경로 |
| `vision_model:=truth` (또는 `gt`) | **인식 끔 → 봉투 위치를 Isaac 장면에서 정답으로 읽음** (모델·venv 없이 돌릴 때) |
| `vision_conf:=0.70` | 임계값 (detect / 시연 화면 / vision_pick 공통) |
| `yolo_view:=false` | rqt 시연 창 끔 |
| `save_frames:=true` | 손목 원본·오버레이 프레임을 `captures/live_scenario/<시각>/` 에 저장 |
| `wrist_cam:=true` | Isaac 뷰포트를 손목 카메라 시점으로 |

## 4. 단독 실행 / 테스트 (Isaac 없어도 됨)

```bash
cd ~/echo_trash && source scripts/echo_env.sh && source /opt/ros/jazzy/setup.bash && source install/setup.bash
export PYTHONPATH=$PWD/src/echo_trash_perception:$PYTHONPATH

# 1) 노드만 띄우기 (Isaac 이 Play 중이면 실제 손목 영상 사용)
"$ECHO_YOLO_PY" -m echo_trash_perception.nodes.perception_node \
    --ros-args -p model:=prod -p conf_threshold:=0.70 -p publish_debug_image:=true

# 2) Mock 카메라 + 3모드 검증 + 발표용 그림 (입력 이미지 폴더 필요)
"$ECHO_YOLO_PY" -m echo_trash_perception.tools.test_perception_node \
    --images-dir <이미지 폴더> --out-dir docs/evidence/perception --max-images 8 --conf 0.70

# 3) 서비스 직접 호출 (이미지 한 장)
ros2 service call /echo_trash/perception/infer common_interfaces/srv/InferPerception \
  "{mode: infer_image, request_json: '{\"image_path\": \"/abs/path/frame.png\", \"conf_threshold\": 0.7}'}"
```
(`InferPerception.srv` 의 정확한 필드는 `ros2 interface show common_interfaces/srv/InferPerception` 로 확인)

시연 화면: `ros2 run rqt_image_view rqt_image_view /echo_trash/yolo/image_annotated`

## 5. 봉투 감지 서비스 (미션이 쓰는 쪽)

미션은 인지 노드를 직접 부르지 않고 `isaac_sim_adapter` 의 **`/echo_trash/detect_trash`** (`common_interfaces/srv/DetectTrash`)를 부릅니다.
어댑터가 팔을 관측 자세로 옮겨 손목 카메라로 노란 점선 구역을 보고 → 인지 노드 `detect_3d` → 봉투 월드 위치 + "지금 자리에서 잡히는지" 계획까지 돌려줍니다.

```bash
ros2 service call /echo_trash/detect_trash common_interfaces/srv/DetectTrash "{room_number: 3, target_frame: map}"
```

## 6. 데이터셋 / 학습 (참고)
- 설계·벤치마크: `docs/10_PERCEPTION_DATASET_AND_BENCHMARK_GUIDE.md`, `docs/11_LIVE_BAG_GT_BENCHMARK_GUIDE.md`, `docs/benchmark_results/`
- Replicator 수집: `src/echo_trash_perception/echo_trash_perception/dataset/replicator_collector.py` (changro_map 배경)
- 학습 스크립트: `src/echo_trash_perception/echo_trash_perception/training/`
- 데이터셋·학습 결과(`datasets/`, `runs/`)는 git 에 없음 (외부 보관)

다음: [05_MODELS.md](05_MODELS.md)
