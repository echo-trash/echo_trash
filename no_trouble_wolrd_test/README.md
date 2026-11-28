# no_trouble_wolrd_test

`changro_pjt` 복도 맵 위에 두 대의 AMR과 20L 물리 쓰레기봉투 3개를 즉시 시험할 수 있게 저장한 Isaac Sim 테스트 환경입니다.

## 포함된 구성
- **복도 맵**: `'ㄴ'`자 흰색 바닥 + 반시계 열림 문 3개 (`map/corridor_env.usd` 기반, PhysX 120Hz)
- **엘리베이터 앞 AMR 2대** *(엘베 내렸을 때 기준 좌 `arm_amr`, 우 `tray_amr`, 복도 정면 `-Y`)*
  - `/World/arm_amr` (`(-5.97, 2.90, 0.01)`, `yaw = -90°`): **`EnabledSelfCollisions = True`** 적용 *(팔 `link_3~6`·그리퍼 ↔ AMR 차체·받침대·바퀴 실제 충돌 활성, 뚫림 방지)*
  - `/World/tray_amr` (`(-7.81, 2.90, 0.01)`, `yaw = -90°`)
- **20L 물리 쓰레기봉투 3개** *(리본 제거, 독립 강체, 편심 무게중심·관성·`convexDecomposition`·비닐 마찰/감쇠)*
  - 1호실 앞 `/World/TrashBags/TrashBag_20L_1`: `(-8.17, -1.41)`, `4.2 kg`
  - 2호실 앞 `/World/TrashBags/TrashBag_20L_2`: `(-3.13, -2.97)`, `4.8 kg`
  - 3호실 앞 `/World/TrashBags/TrashBag_20L_3`: `(-2.93, -0.47)`, `5.0 kg`

## 바로 시험하는 방법
1. **Isaac Sim에서 열기**
   - GUI `File → Open`으로 `no_trouble_wolrd_test/no_trouble_wolrd_test.usd` 열기 *(또는 `load_no_trouble_wolrd_test.py` 실행 시 ScriptNode opt-in 자동 적용)*
   - **Play** 버튼 클릭
2. **ROS 2 테스트 노드 실행 (`arm_tray_amr_testing`)**
   ```bash
   cd ~/echo_trash
   source scripts/ros_net_env.sh 123
   colcon build --packages-select arm_tray_amr_testing --symlink-install
   source install/setup.bash
   ros2 run arm_tray_amr_testing arm_tray_amr_testing
   ```
3. **원하는 방 호출 (`1`·`2`·`3`호실 / `0` 엘리베이터 복귀)**
   ```bash
   ros2 topic pub --once /echo_trash/call_room std_msgs/msg/Int32 "{data: 1}"
   ```
