# 05. 인식만 테스트 (손목 D455 + 상주 인지 노드)

모델·별칭은 [`docs/run_guide/05_MODELS.md`](../run_guide/05_MODELS.md). 기본 `prod` = RF-DETR-Nano v3 (저장소에 포함).
인지 노드는 **인식 venv 파이썬(`$ECHO_YOLO_PY`)** 으로 실행합니다.

## A. Isaac 없이 — 웹캠 / 샘플 이미지 + 오프라인 자동 테스트 (노트북에서)

1) **오프라인 2계층 자동 검증** (`ApproximateTimeSynchronizer` + `tf2_ros` + `Trigger` + `Detection3DArray` + `PointCloud2`):
```bash
unset FASTRTPS_DEFAULT_PROFILES_FILE
pytest -v src/echo_trash_perception/test/test_perception_sync_node.py
```

2) **웹캠(또는 정지 이미지)으로 라이브 연동 확인** (`echo_trash_tools`):
```bash
# 🅡-1 웹캠 → 손목 카메라 네임스페이스로 리매핑 발행 (정지 이미지 시 -p image_path:=<경로> 추가)
ros2 run echo_trash_tools webcam_publisher --ros-args -r __ns:=/arm_robot/wrist_camera

# 🅡-2 인지 노드 (GPU 없는 노트북은 자동으로 CPU 폴백, Compressed 테스트 시 -p use_compressed_rgb:=true)
ros2 run echo_trash_perception perception_node --ros-args -p model:=v3_yolo26n

# 🅡-3 추론 1회 트리거 및 결과 확인
ros2 topic echo /echo_trash/detections_3d --once &
ros2 service call /echo_trash/perception/trigger std_srvs/srv/Trigger "{}"
```

3) **저장된 실환경 6장 리포트 생성**:
```bash
ros2 run echo_trash_perception test_perception_node \
    --images-dir docs/evidence/perception/raw --out-dir captures/perception_test --max-images 6 --conf 0.70
```
✅ `captures/perception_test/` 에 `vis/`(마스크 오버레이), `grid_perception_node.png`, `perception_node_report.{json,md}`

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

## C. 미션이 쓰는 "봉투 찾기" 서비스 (팔 이동 + 인지 Trigger + 3D 위치 + IK 도달성 점검)
B 상태에서 🅡 표준 조작 노드(`manipulation_node`) 실행 후 호출:
```bash
ros2 run echo_trash_manipulation manipulation_node --ros-args -p use_sim_time:=true
ros2 service call /echo_trash/detect_trash common_interfaces/srv/DetectTrash "{room_number: 3, target_frame: map}"
```
✅ `detected: true`, `target` (map 좌표), `message` JSON (재배치 제안 포함). Arm 이 해당 문 앞에 있어야 의미가 있음.

## 관련 파일
`src/echo_trash_perception/echo_trash_perception/{nodes/perception_node.py, nodes/sync_buffer.py, perceptors/, tools/test_perception_node.py}`, `src/echo_trash_tools/echo_trash_tools/webcam_publisher.py`, `models/registry.yaml`
