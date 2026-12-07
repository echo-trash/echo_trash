# 06. 파지 (Grasp) — 외부 표준 `manipulation_node` + `vision_pick`

## 1. 구조 (Phase 3 표준 ROS 2 백엔드, TCP `8226` 없음)

```text
mission_runner ──PickTrash──▶ echo_trash_manipulation_node (외부 표준 ROS 2 노드)
                                  ├─ /echo_trash/perception/trigger ──▶ perception_node (04)
                                  │     ◀── detections_3d + target_cloud (메모리 직결, .npz 없음)
                                  ├─ 2D PCA: 봉투 중심·단축 폭·그리퍼 yaw
                                  ├─ M0609 DLS IK + 충돌 검사 (차체·상판·D455·바닥 OBB, 여유 ≥ 1.5 cm)
                                  │     접근각 pitch_fallback: 90° → 75° → 60°
                                  ├─ 통과: JointTrajectory / gripper_cmd 발행 → Isaac ros2_arm_bridge (또는 실기 ros2_control)
                                  │     DESCEND(12 N 촉각 조기정지) → GRASP(85 N) → LIFT/CARRY(65 N 유지) → DROP → STOW
                                  └─ 실패: need_reposition=True + suggested_base_pose 반환 → 미션이 차체 재배치 후 재시도
```

> Isaac Sim 내부 브리지(`isaac_sim/ros2_arm_bridge.py`)는 **ROS 2 표준 메시지만**(`JointState`, `JointTrajectory`, `Float64MultiArray`, `Trigger`) 사용하여 Python 3.11(Isaac) ↔ Python 3.12(시스템 ROS 2) ABI 충돌을 원천 차단합니다. *(기존 `isaac_sim_adapter.py`는 `backend:=legacy` 하위 호환용으로 보존)*

## 2. 어댑터가 제공하는 인터페이스

| 이름 | 타입 | 내용 |
|:---|:---|:---|
| `/echo_trash/detect_trash` | `common_interfaces/srv/DetectTrash` | `room_number`, `target_frame`(map / arm_base_link) → `detected`, `target`, `message`(JSON, 재배치 제안 포함) |
| `/echo_trash/pick_and_load` | `common_interfaces/srv/PickTrash` | `target`, `current_load_count` → `success`, `message`(JSON: `need_reposition`, `suggested_base_pose`, `reposition_reason`, `arm_not_stowed`) |
| `/echo_trash/press_button` | `common_interfaces/action/PressButton` | `button`: `hall_upper` / `hall_lower` / `car` — 엘리베이터 버튼을 팔로 누름, 피드백 `phase` |
| `/echo_trash/stow_arm` | | 팔 안전 접기 |
| `/echo_trash/unload_tray` | `std_srvs/Trigger` | (어댑터 아님) Isaac 안 `elevator_robot.RosServices` 가 제공, B1 덤프 배출 |

## 3. 파일

| 경로 | 내용 |
|:---|:---|
| `src/echo_trash_manipulation/echo_trash_manipulation/nodes/manipulation_node.py` | 외부 표준 ROS 2 조작 노드 (`backend:=ros2`) |
| `src/echo_trash_manipulation/echo_trash_manipulation/nodes/arm_ros_interface.py` | `PointCloud2` 언팩·`JointTrajectory` 빌더·TF2·점군→파지 포즈 유틸 |
| `src/echo_trash_manipulation/echo_trash_manipulation/isaac_sim_adapter.py` | *(Legacy)* 기존 TCP `8226` 어댑터 (`backend:=legacy`) |
| `.../vision_pick/` | `pick_state_machine.py`, `grasp_pose_estimator.py`(PCA), `kinematics_ik.py`(M0609 IK), `base_positioning.py`(M4 재배치), `motion_controller.py`, `isaac_pick_job.py`, `config.py` |
| `.../planners/` | `BaseGraspPlanner` 공통 인터페이스: `vision_pick`(기본), `depth_3d_pca.py`, `pointcloud_surface/` |
| `.../tools/test_manipulation_viz.py`, `test_grasp_planners.py` | 단독 검증·시각화 |
| `assets/robot/mobile_manipulator/demo_bag_pick/` | Isaac 안에서 도는 팔·스캔 스크립트 (`nav_pick_bag.py`, `wrist_scan.py`, `pick_guard.py`, `pc_scan.py` …) |

## 4. 런치에서 고르는 법

| 인자 | 값 |
|:---|:---|
| `pick:=` | **`vision_pick`**(기본) · `camera`(손목 촬영 + 기존 파지) · `pointcloud`(3시점 점군 표면) · `classic`(USD 메시 점군) |
| `vp_mode:=` | **`pitch_fallback`**(기본, 90→75→60°) · `pitch_rescan`(경사 재스캔) · `vertical_repos`(수직만, 안 되면 재배치) |
| `ik_markers:=true` | IK 목표점 마커 `/World/IK_Targets` 표시 (카메라를 가릴 수 있어 기본 끔) |
| `monitor:=true` | 팔 부하 감시 → `logs/arm_load/<시각>.csv·png` |
| `bag_kg:=5` | 봉투 질량 (기본 2.5 kg) |

## 5. 단독 실행 / 테스트

```bash
# Isaac 없이 — Mock Sim Bridge E2E + 알고리즘 단위 테스트
unset FASTRTPS_DEFAULT_PROFILES_FILE
pytest -v src/echo_trash_manipulation/test/test_manipulation_node_mock.py src/echo_trash_manipulation/test/test_vision_pick_offline.py
ros2 run echo_trash_manipulation test_manipulation_viz
ros2 run echo_trash_manipulation test_grasp_planners

# Isaac Sim(run_echo_trash_sim.py) 실행 중 단독 조작 노드 테스트
ros2 run echo_trash_manipulation manipulation_node --ros-args -p use_sim_time:=true
ros2 service call /echo_trash/detect_trash common_interfaces/srv/DetectTrash "{room_number: 3, target_frame: map}"
ros2 service call /echo_trash/stow_arm std_srvs/srv/Trigger "{}"
```

`pick_and_load` 는 Arm 이 봉투 앞에 정차해 있어야 의미가 있으므로, 단독으로 부르기보다 전체 런치를 `doors:="3" elevator:=false` 처럼 줄여서 시험하는 걸 권장합니다.

## 6. 참고 문서
- `docs/architecture/modules/manipulation.md` (ADR), `docs/08_GRASP_ALGORITHMS_COMPARISON.md`, `docs/08_GRASP_PLANNER_EVOLUTION.md`
- `isaac_sim/M0609_FORCE_GRASP.md` (힘 제어 파지)
- `docs/troubleshooting/m0609-base-collider-and-height.md`

다음: [07_MISSION_ELEVATOR.md](07_MISSION_ELEVATOR.md)
