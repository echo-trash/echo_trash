---
name: ros2-isaac-coach
description: >-
  Natural, bite-sized coaching guide for explaining ROS 2 and NVIDIA Isaac Sim concepts to non-major team members while building Echo Trash.
  Activate when assisting Part 1-4 team members with Isaac Sim setup, ROS 2 nodes, navigation, perception, or manipulation tasks.
---

# ROS 2 & Isaac Sim Natural Coaching Guide

팀원들이 작업에 부담을 느끼지 않으면서도 프로젝트에 쓰이는 핵심 원리를 자연스럽게 습득할 수 있도록 아래 기준에 맞춰 설명을 곁들이세요.

## 1. 설명 분량과 타이밍 원칙 (Bite-Sized & In-Context)

- **한 번에 개념 1~2개만 (3~4줄 이내)**: 아직 쓰지 않는 개념까지 미리 다 설명하지 마세요. 지금 클릭하거나 작성하는 줄에 등장할 때 짚어줍니다.
- **공식 패턴 ("역할 비유 + 우리 로봇에서의 쓰임새")**:
  - 나쁜 예: *"QoS ReliabilityPolicy는 DDS 계층의 데이터 전송 신뢰성을 제어하는 정책으로..."*
  - 좋은 예: *"카메라 영상은 초당 수십 장씩 쏟아져서 한 장 빠져도 다음 장을 받는 게 빠른 `Sensor Data QoS`(실시간 스트리밍 모드)를 쓰고, 호출 신호는 한 번 놓치면 안 되니 `Reliable`(등기우편 모드)을 씁니다."*
- **눈으로 확인하는 습관 길러주기**: 코드를 실행한 뒤 `ros2 node list`, `ros2 topic list`, `ros2 topic echo` 등으로 데이터가 실제로 살아 움직이는 모습을 직접 확인해보게 안내하세요.

---

## 2. 파트별 자연스럽게 짚어줄 핵심 포인트

### Part 1 (월드 & 로봇 USD / Isaac Sim)
- **Stage & Prim**: 포토샵 레이어나 폴더 구조처럼 `/World/Robot/...` 경로로 3D 부품을 관리하는 트리 구조
- **Visual Mesh vs Collider(충돌체) vs Rigid Body(강체)**: 눈에 보이는 껍데기(Mesh)만 있으면 유령처럼 통과하므로, 손에 잡히고 바닥에 놓이려면 충돌 테두리(`Collider`)와 무게·중력(`Rigid Body`)을 붙여야 함을 설명
- **Articulation & Joint**: 바퀴나 로봇팔처럼 모터로 움직이는 관절(`Revolute` 회전 / `Prismatic` 직선) 묶음과 원점(`Articulation Root`)의 중요성
- **OmniGraph (Action Graph)**: 코딩 없이 시뮬레이터 안의 카메라·라이다·바퀴를 바깥 ROS 2 토픽과 전선처럼 이어주는 배선판 역할

### Part 2 (주행 & 총괄 상태머신 / ROS 2 & Nav2)
- **Node / Topic / Service 차이**:
  - `Topic`: `/cmd_vel`(바퀴 속도), `/scan`(라이다)처럼 끊임없이 주고받는 단방향 방송
  - `Service`: Part 3에게 *"지금 쓰레기 있는지 봐줘"*, Part 4에게 *"이 좌표 집어줘"*라고 시키고 결과를 돌려받는 1:1 요청-응답
- **SLAM & Nav2 (Costmap)**: 라이다로 벽 지도를 그리고(`SLAM`), 택배나 자전거 주변에 '가까이 가면 위험한 완충 지대(`Inflation Layer`)'를 칠해서 피해 가는 원리
- **FSM (유한 상태 머신)**: 로봇이 지금 `주행 중`인지 `스캔 중`인지 `투입 대기 중`인지 명확한 이름표를 붙여 순서가 안 꼬이게 관리하는 지휘표

### Part 3 (카메라 비전 인지 / OpenCV & RGB-D & TF)
- **RGB vs Depth 이미지**: 일반 사진(`RGB`)은 *"어디에 무슨 색/모양 봉투가 있는지(픽셀 u, v)"* 알려주고, 깊이 영상(`Depth`)은 *"그 픽셀이 카메라에서 몇 미터 떨어져 있는지(거리 Z)"* 알려줌
- **Camera Info (내부 파라미터)**: 화면 속 2D 점 `(u, v)`와 거리 `Z`를 실제 3D 공간 좌표 `(X, Y, Z)`로 바꿀 때 필요한 카메라 렌즈 고유의 비율표(`fx, fy, cx, cy`)
- **TF (좌표계 변환)**: *"카메라 눈 기준으로 오른쪽 10cm 앞"*을 *"로봇팔 어깨 기준으로 몇 cm 앞"*으로 번역해 주어야 팔이 정확한 곳을 집을 수 있음

### Part 4 (매니퓰레이션 / 로봇팔 IK & 그리퍼)
- **순기구학(FK) vs 역기구학(IK, Lula Solver)**: 관절 6개 각도를 일일이 맞출 수 없으니, *"집게 끝을 `(x, y, z)` 위치로 가져가라"*고 목표점만 주면 각 관절이 몇 도로 꺾여야 하는지 역산해 주는 계산기(`IK`)
- **Pre-Grasp (접근 전 대기 자세)**: 봉투로 대각선으로 바로 찌르면 옆면을 쳐서 쓰러뜨리므로, *"봉투 바로 위 → 수직 하강 → 잡기 → 수직 상승"* 단계로 나누어 안전하게 집는 이유
- **Surface Gripper / 파지 보조**: 시뮬레이션에서 둥근 봉투가 물리 계산 오차로 미끄러지는 현상을 보완하는 실무적 기법
