# M0609 · A안 2FGP20 · 20L 봉투 시험

Isaac Sim 5.1에서 곡면 핑거로 0.27 × 0.27 × 0.45 m, 5 kg 봉투를 잡는 시험이다. 봉투는 마찰과 충돌이 적용된 강체다. 비닐 변형과 면적당 압력은 모델링하지 않는다.

## 재현

저장된 시험 월드는 [m0609_force_grasp_world.usda](m0609_force_grasp_world.usda)로 바로 열 수 있다. M0609, A안 그리퍼, 20L 봉투는 저장소 내부 상대 경로로 연결되어 있다. 파란 격자, 조명, 85 N 설정도 포함된다. 월드를 연 뒤 아래 4단계를 수행하면 Play에 파지 동작이 연결된다.

월드를 직접 다시 구성하려면 다음 순서로 진행한다.

1. Isaac Sim에서 시험할 스테이지를 연다. 파란 격자와 충돌 바닥을 추가하므로 빈 시험 스테이지에서 시작하는 편이 좋다.
2. 저장소의 `assets/robots/comparison/m0609/m0609.usd`를 사용한다. 다른 M0609 USD를 쓸 때도 `/Root/m0609`가 필요하다.
3. Isaac Sim Script Editor에서 아래 예시의 절대 경로 두 개를 바꾸고 실행한다. `READY`가 출력되면 다음 단계로 넘어간다.

   ```python
   import os
   from pathlib import Path
   os.environ["ECHO_TRASH_REPO"] = "/path/to/echo_trash"
   os.environ["ECHO_M0609_USD"] = str(Path(os.environ["ECHO_TRASH_REPO"]) / "assets/robots/comparison/m0609/m0609.usd")
   setup = Path(os.environ["ECHO_TRASH_REPO"]) / "isaac_sim/m0609_force_grasp_setup.py"
   exec(compile(setup.read_text(), str(setup), "exec"))
   ```

4. 같은 에디터에서 `isaac_sim/m0609_force_grasp.py`를 한 번 실행한다. 준비 메시지가 나온 뒤 **Play**를 누르면 시험이 시작된다. 새 Isaac Sim 세션에서는 연결을 다시 등록해야 한다. 반복 시험은 Stop으로 초기 상태로 돌아간 뒤 Play를 누른다.

## 변경 과정과 관측 결과

- 초기 1.2 m 배치에서는 수평 접근 자세를 계산하지 못해 봉투를 베이스 앞 0.78 m로 옮겼다. 위치 제어로 양쪽 핑거를 닫고 수평 방향을 유지한 시험에서는 상승 목표 39 cm에서 봉투가 실제로 33.1 cm 올라갔고 유지 중 낙하가 없었다.
- 양쪽 핑거에 PhysX 접촉 보고를 Play 전에 활성화한다. 두 센서를 확인한 뒤 팔이 출발한다. 접근 마지막 25 cm는 연속으로 움직이고 끝부분에서 감속한다.
- 파지점은 형상 중심 7 cm 아래를 기준으로 −1/0/+1 cm 중 하나를 고른다. 목표 깊이와 조기 접촉을 검사한다. 기본 전진 보정은 15 mm다.
- 각 핑거와 봉투 사이에서 읽은 접촉력으로 닫힘 위치를 조절한다. `/World/ArmComparison/M0609`의 `echo:targetPadForceN`은 핑거당 목표값이며 65~85 N 범위에서 조정할 수 있다. 기본값은 85 N이다. 65 N 시험 중에는 봉투가 약 3.2 cm 올라간 뒤 파지를 잃은 기록이 있다. 75 N에서는 사용자가 안정적인 결과를 확인했다.
- 최신 85 N 실행은 몸쪽 거리와 손목 각도를 조합한 30개 후보 중 가장 높은 연속 경로를 선택했다. 기록상 목표 상승은 80 cm, 봉투 실측 상승은 약 72.8 cm였다. 경로는 몸쪽 40 cm 이동과 손목 −30°를 사용했다. 유지 단계에서 재생이 중단되어 10초 유지 완료는 확인되지 않았다.
- 후보는 역기구학과 관절 한계로 평가한다. 이 결과는 탐색 후보 중 최대 높이이며 로봇의 전역 최대 높이, 전체 경로 충돌 검사, 반복 성공률 또는 실제 하드웨어 가반하중 검증을 의미하지 않는다.

실행 로그는 시스템 임시 디렉터리의 `echo_m0609_force_M0609.json`에 남는다. 파지 높이, 접촉력, 선택 경로, 봉투 상승량을 비교할 수 있다.
