# [트러블슈팅] M0609 `base_link` 케이블 텐트 콜라이더 및 `arm_base_joint` `4.52 cm` 높이 어긋남 해결

- **브랜치 / 파일명**: `troubleshoot/m0609-base-collider-and-height` → `docs/troubleshooting/m0609-base-collider-and-height.md`
- **담당 파트 / 작성자**: Part 1 / Lead
- **상태**: `해결 완료`
- **관련 파일 / 토픽**:
  - `assets/robot/mobile_manipulator/mm_config.py`
  - `assets/robot/mobile_manipulator/build_robot.py`
  - `assets/robot/mobile_manipulator/mobile_manipulator_m0609c.usd`
  - `assets/robot/mobile_manipulator/build_report_m0609c.json`
  - `isaac_sim/compare_arm_amr_parts.py`

---

## 1. 재현 조건
- **실행 환경**: Ubuntu 24.04 / Isaac Sim 5.1.0 (`ROS_DOMAIN_ID=122`, PhysX TGS 120 Hz)
- **재현 절차**:
  1. `assets/robot/mobile_manipulator/mobile_manipulator_m0609c.usd`를 스테이지에 스폰하고 뷰포트 `Show By Type -> Physics -> Colliders -> All` 활성화
  2. `Stop` 상태에서 M0609 베이스 플랜지와 받침대(`arm_mount_link`) 상판 간격을 확인한 뒤 `Play` 실행

## 2. Before (수정 전 증상·수치)
1. **케이블 꼬다리 `convexHull` 거대 텐트 콜라이더**:
   - `M0609/Model/base_link/collisions`가 후면 하네스 케이블 끝단(`y = -0.340 m`, 받침대 상판 `±0.175 m` 바깥 `16.5 cm` 돌출)까지 포함한 메시에 `convexHull`로 생성되어, 실제 빈 공간에 거대한 삼각뿔 모양 충돌 벽이 형성됨.
2. **Stop vs Play `4.52 cm` 높이 불일치**:
   - `Stop` 상태에서는 팔 바닥이 받침대 상판(`z = 0.680 m`)보다 `4.52 cm` 위(`z = 0.7252 m`)에 떠 있으나, `Play`를 누르는 순간 팔이 `0.680 m`로 확 내려앉아 케이블 꼬다리가 상판 아래로 파묻힘.
   - `arm_base_link` TF(`0.7252 m`)와 실제 물리 팔(`0.680 m`) 사이에 `4.52 cm` Z축 오차 발생.

![before_tent](./images/m0609-base-collider-and-height_before_tent.jpg)
![before_gap](./images/m0609-base-collider-and-height_before_gap.png)

## 3. 예상되는 원인 (가설 및 검증 과정)
- [x] **가설 1**: `M0609/base_link/visuals` 메시에 케이블이 포함되어 `collisions`(`convexHull`)와 BBox 하단이 `-0.0452 m`까지 확장되었을 것 → **맞음** (`m0609.usd` 실측 결과 전체 범위 `[-0.1152, -0.3397, -0.0452] ~ [0.0912, 0.0912, 0.0520]`, 케이블 제외 몸통 `[-0.0912, -0.0912, 0.0] ~ [0.0912, 0.0912, 0.0520]`).
- [x] **가설 2**: `build_robot.py`에서 `mount_z_offset`을 팔 배치와 TF에만 반영하고 `arm_base_joint`(`FixedJoint`)에 누락했을 것 → **맞음** (`arm_t`는 `S.top_z + mount_z_offset`인 반면 `j2.CreateLocalPos0Attr`는 `S.height`만 사용).

## 4. 실제 근본 원인
1. `m0609.usd`의 `base_link/collisions`에 하네스 케이블이 포함되어 `convexHull`이 불필요한 공중 영역까지 뻗고 바닥이 `-0.0452 m`로 내려감 (`mount_z_offset = 0.0452 m` 보정의 원인이 됨).
2. `build_robot.py`의 `arm_base_joint` `localPos0`가 `S.height` (`0.35 m`)로 고정되어 있어, `Play` 시 PhysX `FixedJoint`가 `arm_mount_link` 상판(`z = 0.680 m`) 위치로 팔을 강제 인하(`-4.52 cm`)시킴.

## 5. 해결 방법
1. **원통 콜라이더 교체 (`mm_config.py`, `build_robot.py`)**:
   - `Model/base_link/collisions`의 `physics:collisionEnabled = False`로 비활성화.
   - 실측 몸통 치수에 맞춘 `Model/base_link/base_cylinder_collider` (`Cylinder`, `radius = 0.092 m`, `height = 0.052 m`, `center_z = 0.026 m`, `contactOffset = 0.008 m`) 추가.
2. **높이 및 조인트 정합**:
   - `ARM_M0609C.mount_z_offset`을 `0.0 m`로 변경해 플랜지 바닥을 상판(`0.680 m`)에 밀착.
   - `arm_base_joint` `localPos0`를 `S.height + C.ARM.mount_z_offset`으로 수정해 모든 `ArmSpec`에서 Stop/Play/TF 높이 일치 보장.
3. **추가 통합**: `chassis_full_collider`, `mount_core_collider`, 센서(`lidar`/`camera`) 하우징 콜라이더, `joint_1~6` 현실 토크 제한(`180/180/130/60/60/60 Nm`)을 `build_robot.py`에 정식 반영.

## 6. After (수정 후 검증 결과)
- **정량 비교 (Before → After)**:
  | 항목 | Before | After |
  | --- | --- | --- |
  | `M0609/base_link` 콜라이더 | 케이블 포함 `convexHull` (`43.1 cm` 폭) | 몸통 원통 `Cylinder` (`r=0.092 m, h=0.052 m`) |
  | `stand~arm_base_link` Stop 간격 | `4.52 cm` 뜸 (`-0.0452 m`) | **`0.00 cm` 밀착 (`0.0 m`)** |
  | `arm_base_link` TF Z좌표 | `0.7252 m` (Play 시 `0.680 m`로 4.52 cm 어긋남) | **`0.6800 m` (Stop/Play/TF 일치)** |
  | 5초 평면 정지 안정성 | XY `0.72 mm`, Z `0.13 mm`, 기울기 `0.0268°` | **XY `0.50 mm`, Z `0.04 mm`, 기울기 `0.0085°`** |
  | 복도 20L(5 kg) 파지→Tray 적재 | 성공 (차체 기울기 `0.0003°`) | **성공** (`FK 오차 0.0 mm`, `tray_kg=5.00 kg`, 기울기 `0.0003°`) |
- **타 파트 연동 영향**:
  - Part 3 / Part 4: `arm_base_link` Z 높이가 `0.7252 m` → `0.6800 m`로 실물 상판 기준에 정확히 정렬됨 (`pick_place_bags.py`는 런타임 `base_link_0` 기준 IK를 사용하므로 별도 수정 없이 통과 확인).

![after_cylinder](./images/m0609-base-collider-and-height_after_cylinder.png)
![after_compare](./images/m0609-base-collider-and-height_after_compare.png)
