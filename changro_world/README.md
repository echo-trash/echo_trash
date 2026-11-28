# changro_world

L자 아파트 복도 환경에 **M0609 + 2FGP20 곡면 그리퍼 Arm AMR**, **Tray AMR**, **현실 물리 20L 쓰레기 봉투 3개**, 그리고 **전체 차체·마운트·센서 물리 충돌**을 통합 구성한 Isaac Sim 테스트 월드입니다.

## 포함 파일
- `changro_world.usd`: 상대 경로(`../assets/...`) 참조로 저장된 메인 Isaac Sim 스테이지
- `load_changro_world.py`: ScriptNode opt-in 및 스테이지 오픈을 자동 수행하는 로더 스크립트

## 씬 구성
- **맵**: `/World/Corridor_All` (L자 아파트 복도 + 엘리베이터 홀 + 세대 현관문 1~3호실)
- **Arm AMR**: `/World/arm_amr_m0609c` (`../assets/robot/mobile_manipulator/mobile_manipulator_m0609c.usd`)
  - 스폰 위치: `(-5.97, 2.90, 0.015)`, `yaw = -90°` (엘리베이터 왼쪽 앞)
  - 자체 충돌 활성화(`EnabledSelfCollisions = True`), `link_5 ↔ Housing` 인접 페어 필터 적용
  - 전체 차체 콜라이더(`chassis_full_collider`, `0.752 × 0.502 × 0.240 m`), 마운트 내부 코어 콜라이더(`mount_core_collider`), 라이다/카메라 콜라이더 적용
  - M0609 관절 `maxForce` 현실 토크 제한(`180 / 180 / 130 / 60 / 60 / 60 N·m`)
- **Tray AMR**: `/World/tray_amr` (`../assets/robot/tray_amr/tray_amr.usd`)
  - 스폰 위치: `(-7.81, 3.15, 0.01)`, `yaw = -90°` (엘리베이터 오른쪽 앞)
  - 전체 차체 콜라이더(`chassis_full_collider`, `0.752 × 0.502 × 0.240 m`), 라이다/카메라 콜라이더, `trash_basket`(4면 벽+바닥) 콜라이더 활성화
  - Arm AMR ↔ Tray AMR 상호 물리 충돌 활성화
- **20L 쓰레기 봉투 (`/World/TrashBags/TrashBag_20L_1~3`)**:
  - `full-trash-bag-tied.usd` (`convexDecomposition`, LDPE 마찰 `0.65/0.55`, 반발 `0.02`, 편심 CoM)
  - 1호실: `(-8.17, -1.41, 0.01)` / `4.2 kg`
  - 2호실: `(-3.13, -2.97, 0.01)` / `4.8 kg`
  - 3호실: `(-2.93, -0.47, 0.01)` / `5.0 kg`

## 실행 방법
Isaac Sim Script Editor 또는 VS Code Isaac Sim 확장에서 `load_changro_world.py`를 실행하거나, Isaac Sim에서 `changro_world/changro_world.usd`를 직접 엽니다.
