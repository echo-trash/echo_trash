# 05. 인식만 테스트 (손목 D455 + 상주 인지 노드)

모델·별칭은 [`docs/run_guide/05_MODELS.md`](../run_guide/05_MODELS.md). 기본 `prod` = RF-DETR-Nano v3 (저장소에 포함).
인지 노드는 **인식 venv 파이썬(`$ECHO_YOLO_PY`)** 으로 실행합니다.

## A. Isaac 없이 — 저장된 실제 손목 영상으로 (노트북에서)

저장소에 들어 있는 손목 카메라 원본 6장(`docs/evidence/perception/raw/`)을 씁니다.

🅡-1 인지 노드
```bash
"$ECHO_YOLO_PY" src/echo_trash_perception/echo_trash_perception/nodes/perception_node.py \
    --ros-args -p model:=prod -p conf_threshold:=0.70 -p publish_debug_image:=true
```
✅ 모델 로드 로그 후 대기 (`ros2 service list | grep perception/infer`)

🅡-2 Mock 카메라 + 3모드 검증 + 그림
```bash
PYTHONPATH=src/echo_trash_perception:$PYTHONPATH "$ECHO_YOLO_PY" -m echo_trash_perception.tools.test_perception_node \
    --images-dir docs/evidence/perception/raw --out-dir captures/perception_test --max-images 6 --conf 0.70
```
✅ `captures/perception_test/` 에 `vis/`(마스크 오버레이), `grid_perception_node.png`, `perception_node_report.{json,md}`
(`--out-dir` 을 `docs/evidence/perception` 으로 하면 저장소의 발표 자료를 덮어씁니다)

이미지 한 장만 직접:
```bash
ros2 service call /echo_trash/perception/infer common_interfaces/srv/InferPerception \
  "{mode: infer_image, request_json: '{\"image_path\": \"$PWD/docs/evidence/perception/raw/00_001_door3_154320.png\", \"conf_threshold\": 0.7}'}"
```
모델 바꿔 비교: 🅡-1 을 `-p model:=v3_yolo11n` 등으로 다시 실행.

## B. 복도 장면에서 실시간 (Isaac 필요)

1) 베이스 장면을 **`--detect yolo`** 로 (손목 카메라 ROS 발행 포함):
```bash
python3 isaac_sim/nav2_test/scene_prepare.py --pick vision_pick --detect yolo
ros2 topic hz /arm_robot/wrist_camera/rgb/image_raw          # ✅ 나와야 함
```
2) 🅡-1 의 인지 노드 실행 → 시연 화면:
```bash
ros2 run rqt_image_view rqt_image_view /echo_trash/yolo/image_annotated
```
3) 봉투를 보게 만들기: Arm 을 문 앞으로 보내고([02_DRIVE.md](02_DRIVE.md) `door3`) 스캔 자세([01_ARM.md](01_ARM.md) B-3).
✅ rqt 화면에 초록 `trash_bag` 마스크. 문·점선·택배상자가 봉투로 잡히지 않는지 확인.

## C. 미션이 쓰는 "봉투 찾기" 서비스 (팔 이동 + 인식 + 3D 위치 + 잡을 수 있는지)
B 상태에서 🅡 어댑터 실행 후 호출:
```bash
ECHO_DETECT=yolo ECHO_VP_MODEL=prod python3 src/echo_trash_manipulation/echo_trash_manipulation/isaac_sim_adapter.py
ros2 service call /echo_trash/detect_trash common_interfaces/srv/DetectTrash "{room_number: 3, target_frame: map}"
```
✅ `detected: true`, `target` (map 좌표), `message` JSON (재배치 제안 포함). Arm 이 해당 문 앞에 있어야 의미가 있음.

## 관련 파일
`src/echo_trash_perception/echo_trash_perception/{nodes/perception_node.py, perceptors/, tools/test_perception_node.py}`, `models/registry.yaml`,
`assets/robot/mobile_manipulator/demo_bag_pick/wrist_cam_ros.py`
