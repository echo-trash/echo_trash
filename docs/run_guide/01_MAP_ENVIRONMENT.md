# 01. 맵 환경 (2층 복도 · 현관문 3개 · 엘리베이터 · B1 쓰레기실 · 가벽 벽화)

## 1. 어떤 파일이 실제로 쓰이나

| 파일 | 역할 |
|:---|:---|
| `assets/scenes/changro_map/changro_map.usd` | **시나리오가 여는 맵** (모든 수정이 이미 저장돼 있음 — 그냥 열면 됨) |
| `assets/scenes/changro_map/textures/` | 벽화 사진 `corridor_photo.jpg`, 호수 표찰 `apt/unit_1xx.png`, 자전거 텍스처 |
| `assets/scenes/corridor_wo_roof/model/` | 복도 메시 재질 텍스처(바닥 카펫, 문, 걸레받이 등) — 맵이 `../corridor_wo_roof/model/` 상대경로로 참조 |
| `second_floor/elevator_controller.py` | 엘리베이터 카·문·버튼 LED 구동부 — 런타임에 `elevator_robot.py` 가 불러 씀 (main 에 포함, 수정하지 말 것) |
| `second_floor/corridor_env.usd` | 엘리베이터·B1 구성 원본 USD — `add_elevator.py` 로 맵을 다시 만들 때만 읽음 |
| `assets/scenes/corridor_env/corridor_env.usd` | 예전 복도 맵 (문 없음). `ECHO_SCENE=corridor` 일 때만 |

맵 선택은 `assets/robot/mobile_manipulator/demo_bag_pick/setup_scene.py` 가 합니다:
`builtins._scene_map` → 환경변수 `ECHO_SCENE` → 기본 **`changro`** (= `changro_map.usd`, main 의 최종 맵. 이름만 이렇고 따로 받을 것은 없음).
`setup_scene.py` 는 맵을 연 뒤 **세션 레이어**에만 로봇·바구니 경첩·쓰레기통 벽 높이를 덧씌우므로 **맵 파일은 바뀌지 않습니다.**

### 맵만 눈으로 보고 싶을 때
Isaac GUI 에서 `File → Open` → `assets/scenes/changro_map/changro_map.usd`. (단위 m, Z-up, defaultPrim `/World`)

## 2. 좌표계 / 전체 배치 (월드 m, Z-up)

```text
            y ↑                         엘리베이터 (x -6.417 ~ -5.517 문, y ≈ 4.0)
              │                    ┌──────────┐
       4.0 ───┼────────────────────┤ Elevator │  ← 2층 호출 버튼 (-6.76, 3.64, z 1.06)
              │  세로 복도          └──────────┘
              │  x -8.46 ~ -5.294         ★ 로봇 시작: Arm (-7.5, 2.3, 180°) / Tray (-7.5, 3.05, 180°)
              │
      -0.264 ─┼──────────┬─────────────── [문1 101호, 북벽 x -2.6~-1.67] ─────┐
              │ [문3     │  가로 복도 (y -3.144 ~ -0.264)                      │ 가벽 + 벽화 (x -0.5)
              │  103호,  │                                                     │
      -3.144 ─┼──서벽]───┴────────── [문2 102호, 남벽 x -4.40~-3.45] ──────────┘
              └──────────────────────────────────────────────────────────→ x
            -8.46                    -5.294                                  -0.5
```

- 2층 바닥 높이 z = 0.01 (무한 충돌 평면), B1 바닥 z = -3.30, 층고 3.31 m
- Nav2 지도 `map` 프레임은 **Arm 시작 자세 기준** (월드와 다름 → [03_NAVIGATION.md](03_NAVIGATION.md))

## 3. 구성 요소별 상세 (prim 경로 / 좌표)

### 3.1 복도 + 흰 바닥 + 벽
- `/World/Corridor_All/Corridor` — 복도 메시 (bbox x -8.552~0.5, y -3.319~4.092, 높이 3.118)
- `/World/Corridor_All/WhiteCorridorFloor` — 흰 바닥 상자 2개 (**보이기만**, 충돌은 꺼 둠)
- `/World/FloorPlane/CollisionPlane` — **실제 바닥 충돌체**: z 0.01 무한 평면, 마찰 0.5 (`/World/Physics_Materials/physics_material`).
  바닥 상자 위에 서면 팔만 움직여도 차체가 수십 mm 밀렸기 때문 (평면으로 바꾸니 0.0~0.1 mm).
- 벽 색: 벽·가벽 모두 흰색 `(0.82, 0.82, 0.80)` 무광 — 회색 벽에서 인식 모델이 벽을 자전거로 오인해서 바꿈 (`set_corridor_wall_color.py`)

### 3.2 현관문 3개 — `/World/Corridor_All/Doors`
| 문 | 호수 | 위치 (월드 bbox 중심) | 복도 쪽 방향 | 봉투 구역 중심 (노란 점선) |
|:---|:---:|:---|:---:|:---|
| `Door_1_North` | 101호 | x -2.13, y -0.24 (북벽) | -y | (-2.874, -0.497) |
| `Door_2_South` | 102호 | x -3.93, y -3.18 (남벽) | +y | (-3.057, -2.870) |
| `Door_3_West`  | 103호 | x -8.46, y -1.55 (서벽) | +x | (-8.181, -2.353) |

- 문짝(`<Door>/HingeBase/DoorLeaf`)은 **kinematic(고정)**. 원래 15 kg 강체+경첩 스프링이라 문 옆에서 Arm AMR 이 혼자 밀렸음. 시나리오상 문을 열 필요 없음.
- 문3 은 원래 위치에서 북쪽으로 0.6 m 옮김(벽 구멍 포함), 경첩 관절은 끔.
- 문 옆 호수 표찰 101/102/103 (`ApartmentCeiling` 안, `textures/apt/unit_10x.png`).
- 봉투는 `nav_spawn_bag.py` 가 런타임에 `/World/test_bags` 아래 생성 (맵에는 없음). 구역(0.5 m 노란 점선) 안 위치는 `bag_offset` 으로 바꿀 수 있음.

### 3.3 장애물 — `/World/Corridor_All/Obstacles`
자전거(`Bicycle_01`, 세로 복도 남쪽), 소화기 3개(`FireExtinguisher_01`), 택배 상자 2묶음(`CardboardBoxes_01/02`, 복도 모퉁이).
충돌체 있음 → Nav2 지도·라이다에 보임. 인식 모델은 `parcel_box`, `fire_extinguisher`, `bicycle` 로 따로 분류.

### 3.4 엘리베이터 — `/World/Corridor_All/ElevatorSystem`
| prim | 내용 |
|:---|:---|
| `Car` | 카(250 kg 강체), x -6.64~-5.29, y 4.105~5.705. 평소 B1 위치 |
| `CarLiftJoint` | Z축 프리즈매틱 관절, 범위 -0.02~3.33 m, drive 강성 120000 / 감쇠 28000. `targetPosition` = B1 기준 높이 (0 = B1, 3.31 = 2층) |
| `Door_upper_L/R`, `Door_lower_L/R` | 2층·B1 미닫이 문 (각 20 kg). 문 면 y 3.977~4.013, 문 폭 0.90 m (x -6.417~-5.517), 한쪽당 0.435~0.445 m 열림 |
| `DoorJoint_*` | X축 프리즈매틱 (L: -0.445~0, R: 0~0.445) |
| `Button_upper_call/ButtonCap` | 2층 호출 버튼 (x -6.835~-6.685, y 3.612~3.664, z 0.96~1.16). Y축으로 **4 mm 이상 눌리면** 호출 |
| `Button_lower_call/ButtonCap` | B1 호출 버튼 (같은 x·y, z -2.35~-2.15) |
| `Car/CloseBtnCap` | 카 안 버튼 (충돌체 없음, 손가락이 닿으면 눌림 → 문 닫고 다른 층으로) |
| `UpperWallPatch` | 2층 엘리베이터 벽 보강판 (y 4.03~4.09, 문 구멍만 뚫림) |
| 재질 `/World/Corridor_All/Looks/BtnLed_*` | 버튼 LED 색 (호출 중 / 도착 표시) |

맵에 들어가며 바꾼 점 (`add_elevator.py`):
- 복도 메시에 남아 있던 "그림 엘리베이터 문짝·앞 벽면"을 지워 진짜 문이 열리면 통과 가능
- 2층 오른쪽 문짝이 복도 동쪽 벽 끝에 걸려 반만 열리던 문제 → 문짝↔벽 충돌 예외(FilteredPairs)
- 무한 바닥 평면이 B1 쪽 강체(카·B1 문·B1 버튼)를 밀어 올리지 않게 평면↔그 강체 충돌 예외.
  로봇이 카를 타고 내려갈 때는 `elevator_robot.py` 가 평면 충돌을 잠깐 끄고, 2층으로 돌아오면 다시 켬

엘리베이터를 **움직이는 코드**는 맵이 아니라 런타임 스크립트 `assets/robot/mobile_manipulator/demo_bag_pick/elevator_robot.py` (→ [07_MISSION_ELEVATOR.md](07_MISSION_ELEVATOR.md)).

### 3.5 B1 쓰레기실 — `/World/Corridor_All/TrashCollectionFloor`
- 바닥 `Floor` (x -8.55~-2.0, y -1.8~4.09, 윗면 z -3.30), 사방 벽(`Wall_*`), B1 엘리베이터 문틀(`Wall_North_*`), 호출 버튼 기둥(`LowerCallPillar`)
- 배출 구역 `DropZonePad` + 줄무늬 `Stripe_*` (x -4.8~-2.3, y -1.2~2.6)
- 조명 `CeilingLight_1/2` (RectLight)
- **쓰레기통 3개** (각 0.85 × 0.85 m, 원래 높이 0.72 m, 상자 5장: `Bottom`, `Wall_E/W/N/S`):

| 쓰레기통 | x 범위 | y 범위 | 비고 |
|:---|:---|:---|:---|
| `Bin_General` | -3.375 ~ -2.525 | 1.425 ~ 2.275 | **초록 통 — 배출 목표** |
| `Bin_Recycle` | -3.375 ~ -2.525 | 0.275 ~ 1.125 | |
| `Bin_Extra`   | -3.375 ~ -2.525 | -0.875 ~ -0.025 | |

- 런타임(`setup_scene.py`, 세션 레이어)에서 세 통 모두 **서쪽 벽(`Wall_W`)만 0.30 m 로 낮춤** → Tray 가 뒤를 붙이고 바구니를 기울이면 봉투가 넘어감. 나머지 3면은 0.72 m 유지.

### 3.6 가벽 + 복도 벽화 (트릭아트) — `PartitionWall`, `CorridorPhoto`
- `PartitionWall`: 가로 복도 동쪽 끝을 막는 가벽 (x -0.5~0.5, y -3.145~-0.263, 높이 3.118). **충돌체 있음** → 주행·Nav2 지도·라이다는 "벽"으로 봄.
- `CorridorPhoto/Panel`: 가벽 앞면 1 mm 앞(x -0.501)에 붙인 사진 판, **충돌체 없음**.
  사진 = `textures/corridor_photo.jpg` — 1번·2번 방 문이 5 m 마다 반복되는 긴 복도(천장·다운라이트·소화기·호수 104~117호 포함)를 Isaac 에서 렌더한 것.
  - 시점: 복도 가운데(y -1.704), 높이 1.56 m, 가벽에서 4.5 m(x -5.0) 근처에서 볼 때 진짜 복도처럼 이어짐. 비스듬히 볼수록 그림인 게 보임.
  - 자체발광(emissive)으로만 보여 줘서 장면 조명을 두 번 받지 않음. 밝기 = `PHOTO_K 0.708 × CALIB (0.899, 0.897, 0.893)` — 경계 앞뒤 밝기를 ±0.5% 로 맞춘 값.
- 벽 색이나 천장 조명을 바꾸면 사진 경계가 어긋남 → `render_corridor_photo.py` 로 사진을 다시 찍어야 함.

### 3.7 천장 · 아파트 마감 — `ApartmentCeiling` (보이기만, 충돌체 없음)
흰 평천장 z 2.4 m + 몰딩, 매입 다운라이트(DiskLight 400000, 1.6 m 간격 — 천장이 Dome 빛을 가려서 이걸로 밝힘),
스프링클러, 연기 감지기, 비상구 유도등, 호수 표찰. 라이다 스캔 높이(z 0.37 m)와 무관.

## 4. 맵을 다시 만들거나 고치고 싶을 때 (선택)

평소엔 필요 없음 (main 의 `changro_map.usd` 에 아래 결과가 전부 반영돼 있음). 맵 파일을 직접 고치는 스크립트들 (Isaac GUI 없이 Isaac 의 python 으로, 여러 번 돌려도 결과 같음):

```bash
d=$(ls -d ~/isaacsim/extscache/omni.usd.libs-* | head -1)
PYTHONPATH=$d LD_LIBRARY_PATH=$d/bin ~/isaacsim/python.sh assets/scenes/changro_map/<스크립트>.py
```

| 스크립트 | 하는 일 | 되돌리기 |
|:---|:---|:---|
| `fix_doors_kinematic.py` | 문 고정, 무한 바닥 평면, 장애물 복사, 문3 이동 + `add_elevator` 호출 | — |
| `add_elevator.py` | `second_floor/corridor_env.usd` 에서 엘리베이터·B1·재질 복사, 벽 구멍, 충돌 예외 | — |
| `set_corridor_wall_color.py` | 벽·가벽 흰색 통일 | — |
| `add_apartment_ceiling.py` | 천장·조명·표찰 | `--remove` |
| `add_corridor_photo.py` | 가벽 벽화 사진 판 | `--remove` |
| `render_corridor_photo.py` | 벽화 사진 다시 렌더 (**Isaac GUI 에서** `python3 isaac_sim/send_isaac.py assets/scenes/changro_map/render_corridor_photo.py`, 결과 `/tmp/corridor_photo.png`·`/tmp/corridor_photo_k.txt`) | — |

⚠ 맵 구조(벽·문·장애물)를 바꾸면 Nav2 지도(`src/echo_trash_navigation/maps/corridor.pgm`)도 다시 만들어야 합니다 (→ 03).

다음: [02_AMR_ROBOTS.md](02_AMR_ROBOTS.md)
