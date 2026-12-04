# 06. 파지 (Grasp) — isaac_sim_adapter + vision_pick

## 1. 구조

```text
mission_runner ──PickTrash──▶ isaac_sim_adapter (시스템 ROS, Python 3.12)
                                  │  인프로세스로 vision_pick 실행
                                  │  Isaac 쪽 팔 동작은 코드 소켓($ECHO_ISAAC_HOST:$ECHO_ISAAC_PORT)으로 전송
                                  ├─ M1 손목 D455 관측 (OBSERVE 자세)
                                  ├─ InferPerception(segment_frames) ──▶ perception_node (04)
                                  ├─ M3 2D PCA: 봉투 중심·단축 폭·그리퍼 yaw
                                  ├─ M4/M5 M0609 해석적 다중 시드 IK + 충돌 검사 (차체·상판·D455·바닥 OBB, 여유 ≥ 1.5 cm)
                                  │      접근각 pitch_fallback: 90° → 75° → 60°
                                  ├─ 통과: 하강 → 파지(패드 힘 85 N 유지) → 리프트 → Tray 바구니 빈 칸에 적재
                                  └─ 실패: need_reposition=True + suggested_base_pose 반환 → 미션이 차체 재배치 후 재시도(최대 3회)
```

왜 어댑터가 Isaac 바깥에 있나: Isaac 안의 rclpy 는 Python 3.11 이라 시스템 ROS(3.12)로 빌드한 `common_interfaces` 를 못 읽음 →
어댑터를 Isaac 이 도는 PC 의 시스템 ROS 로 띄우고, 바깥은 ROS(ICD), 안쪽은 Isaac 코드 소켓.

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
| `src/echo_trash_manipulation/echo_trash_manipulation/isaac_sim_adapter.py` | ROS 서버 (런치가 띄우는 것) |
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
# Isaac 없이 — 알고리즘 검증 + 그림 (docs/evidence/manipulation/ 에 저장)
python3 src/echo_trash_manipulation/echo_trash_manipulation/tools/test_manipulation_viz.py
python3 src/echo_trash_manipulation/echo_trash_manipulation/tools/test_grasp_planners.py

# Isaac Play 중 + 어댑터/인지 노드가 떠 있을 때 (보통은 전체 런치가 띄움)
python3 src/echo_trash_manipulation/echo_trash_manipulation/isaac_sim_adapter.py
ros2 service call /echo_trash/detect_trash common_interfaces/srv/DetectTrash "{room_number: 3, target_frame: map}"
ros2 action send_goal --feedback /echo_trash/press_button common_interfaces/action/PressButton "{button: hall_upper}"
```

`pick_and_load` 는 Arm 이 봉투 앞에 정차해 있어야 의미가 있으므로, 단독으로 부르기보다 전체 런치를 `doors:="3" elevator:=false` 처럼 줄여서 시험하는 걸 권장합니다.

## 6. 참고 문서
- `docs/architecture/modules/manipulation.md` (ADR), `docs/08_GRASP_ALGORITHMS_COMPARISON.md`, `docs/08_GRASP_PLANNER_EVOLUTION.md`
- `isaac_sim/M0609_FORCE_GRASP.md` (힘 제어 파지)
- `docs/troubleshooting/m0609-base-collider-and-height.md`

다음: [07_MISSION_ELEVATOR.md](07_MISSION_ELEVATOR.md)
