# [트러블슈팅] 모듈 시각화 검증에서 발견한 2D PCA 축 반전 및 월드→맵 좌표계 불일치

- **브랜치 / 파일명**: `improve/ros2-module-structure` → `docs/troubleshooting/viz-axis-and-coord-mismatch.md`
- **담당 파트 / 작성자**: 시스템 통합 / jsb
- **상태**: `해결 완료`
- **관련 파일 / 토픽**:
  - `src/echo_trash_manipulation/echo_trash_manipulation/tools/test_manipulation_viz.py`
  - `navigation/tools/viz_nav_trajectory.py`

---

## 1. 재현 조건
- **실행 환경**: 로컬 Ubuntu (ROS 2 Jazzy), 커밋 `2c046ad` (`improve/ros2-module-structure`)
- **재현 절차**:
  1. `python3 src/echo_trash_manipulation/echo_trash_manipulation/tools/test_manipulation_viz.py` 실행 후 `docs/evidence/manipulation/manipulation_pca_ik_reposition.png` 육안 검토
  2. `python3 navigation/tools/viz_nav_trajectory.py` 실행 후 `docs/evidence/navigation/corridor_trajectory_overlay.png` 육안 검토

---

## 2. Before (수정 전 증상·수치)
1. **2D PCA 시각화 축·수치 반전**:
   - 우측 상단(`28°`)으로 길쭉한 타원형 봉투 점군인데, `Major Axis (PCA)` 주황색 화살표가 우측 하단(`-60.4°`) 단축을 가리키고, 제목에도 `long=15.4cm, short=22.1cm`로 장축/단축 수치가 뒤바껴 출력됨.
2. **복도 지도 위 AMR 경로 이탈**:
   - `Door_3_West`가 복도 지도(`163×147 px`) 밖(`x=-7, y=158 px`)에 찍히고, `Start/Elev`에서 벽을 가로지르는 대각선 직선 경로로 표시됨.
   - 오프라인 목업 편대 간격 차트가 실측 데이터처럼 보이는 제목으로 출력됨.

---

## 3. 예상되는 원인 (가설 및 검증 과정)
- [x] **가설 1 (PCA)**: 실제 `compute_world_xy_pca()` 알고리즘 자체가 틀린 것이 아니라, 시각화 스크립트가 반환 튜플 순서를 잘못 언패킹함 → `grasp_pose_estimator.py:116` 확인 결과 `(단축=그리퍼 닫힘축 yaw, width_minor, length_major)` 반환이 정상이며 시각화 스크립트 언패킹 오류로 **확정**.
- [x] **가설 2 (Navigation)**: `nav_bag_target.json`의 `arm_goal_world`(Isaac Sim 월드 좌표계)를 ROS `map` 프레임(`corridor.pgm` 기준)으로 변환하지 않고 그대로 픽셀 투영함 → `go_to_bag.world_to_map(..., _arm_spawn())` 누락으로 **확정**.

---

## 4. 실제 근본 원인
1. **API 반환 규약 오해**: `compute_world_xy_pca()`는 그리퍼 제어 편의를 위해 **단축(그리퍼 닫힘축) 기준 `(yaw_minor, width_minor, length_major)`**를 반환하는데, 시각화 코드가 `(yaw_major, long, short)`로 가정해 90° 반전 표시됨.
2. **좌표 프레임 혼용 (World vs Map)**: Isaac Sim 월드 원점과 Nav2 `map` 원점(Arm AMR 스폰 기준) 사이의 변환(`world_to_map`)을 생략해 지도 밖 좌표로 투영됨.

---

## 5. 해결 방법
1. **2D PCA 시각화 수정 (`010043e`)**:
   - `yaw_a, short_a, long_a = compute_world_xy_pca(pts_a)`로 정확히 언패킹하고, `yaw_a`를 `Gripper Close Axis (Minor)`, `yaw_a + 90°`를 `Major Axis (PCA)`로 매핑.
2. **주행 궤적 시각화 수정 (`48fe67d`)**:
   - `go_to_bag.world_to_map(..., _arm_spawn())`을 적용해 모든 정차점을 정확한 `map` 프레임으로 변환하고, L자 복도 코너 경유점 반영.
   - 오프라인 모드는 `[MOCK NOMINAL]`로 명시하고, 라이브 녹화 모드(`--record-s`)는 `/arm_robot/amcl_pose`·`/tray_robot/amcl_pose` (`map` 프레임) 실측 토픽을 기록하도록 개선.
- **교훈**: 단위 테스트가 `exit code 0`으로 통과하더라도 **시각화 산출물의 물리적·기하학적 육안 검수**가 필수적임.

---

## 6. After (수정 후 검증 결과)
- **정량·시각 비교 (Before → After)**:
  | 항목 | Before | After |
  | --- | --- | --- |
  | 2D PCA 장축 / 단축 표시 | `long=15.4cm, short=22.1cm` (90° 반전) | `long=22.1cm, short=15.4cm`, 주황 장축 우측 상단(`+29.6°`) · 빨강 그리퍼축 우측 하단(`-60.4°`) |
  | 복도 지도 정차점 좌표 | 맵 밖(`x=-7, y=158 px`), 벽 관통 | `Start/Elev → Door 3 → Door 2 → Door 1` 모두 L자 복도 내부 정확 정렬 |
  | 데이터 출처 구분 | 실측/목업 구분 불명확 | `[MOCK NOMINAL]` vs `[LIVE AMCL]` 명시 |
- **타 파트 연동 영향**: 없음 (시각화·검증 도구 내부 수정, 실제 제어/파지 알고리즘 정상 동작 확인)
