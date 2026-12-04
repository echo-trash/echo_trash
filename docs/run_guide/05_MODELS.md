# 05. 인식 모델 가져오기

## 1. 결론: 기본 실행에는 따로 받을 게 없음

main 에는 실전용 가중치가 **git 에 그대로 들어 있습니다** (100 MB 미만이라 git-lfs 없이):

```text
models/
├── registry.yaml            # 별칭 → 경로 (인지 노드가 읽음)
├── wrist_v2/  rfdetr_nano.pth (64 MB), yolo11n_seg.pt, yolo26n_seg.pt, yolov8n_seg.pt
└── wrist_v3/  rfdetr_nano.pth (64 MB, FP16), yolo11n_seg.pt, yolo26n_seg.pt, yolov8n_seg.pt
src/part3_perception/models/
└── echo_trash_yolov8n_seg_v2.pt, echo_trash_yolov8n_seg_v6.pt   # 초기 팀 모델
```

`git clone` 후 `ls -lh models/wrist_v3/` 로 파일 크기가 MB 단위인지 확인하세요 (수백 바이트면 받다가 잘린 것).

## 2. 별칭 (`vision_model:=<별칭>` / 인지 노드 `-p model:=<별칭>`)

| 별칭 | 파일 | 백엔드 | 메모 |
|:---|:---|:---|:---|
| **`prod`** (기본) | `models/wrist_v3/rfdetr_nano.pth` | RF-DETR | v3 우승, trash_bag F1 100%, 초근접 봉투 0.96 |
| `v3_rfdetr_nano` | 같음 | RF-DETR | |
| `v3_yolo11n` | `models/wrist_v3/yolo11n_seg.pt` | YOLO | 박스 오인식 80→2 |
| `v3_yolo26n` | `models/wrist_v3/yolo26n_seg.pt` | YOLO | 문·점선·트레이 오탐 0 |
| `v3_yolov8n` | `models/wrist_v3/yolov8n_seg.pt` | YOLO | |
| `v2_rfdetr_nano`, `v2_yolo11n`, `v2_yolo26n`, `v2_yolov8n` | `models/wrist_v2/*` | | 이전 세대 (v3 보다 벽·상자 오인식 많음) |
| `legacy_v2` / `v2` | `src/part3_perception/models/echo_trash_yolov8n_seg_v2.pt` (fallback) | YOLO | 초기 팀 모델 |
| `legacy_v6` / `v6` | `src/part3_perception/models/echo_trash_yolov8n_seg_v6.pt` (fallback) | YOLO | |
| `legacy_v9` / `v9` | **git 에 없음** → `~/.cache/echo_trash/yolo/echo_trash_yolov8n_seg_v9_stationary.pt` 에 직접 두어야 함 | YOLO | |
| `legacy_rfdetr_L`, `v1_*` | **git 에 없음** (외부 보관) | | |
| 경로 직접 | 예: `vision_model:=/abs/path/best.pt` | 확장자로 판단 (`.pth` → RF-DETR) | |

해석 순서 (`perception_node.resolve_model_spec`): 인자 → `ECHO_YOLO_WEIGHTS` → `ECHO_VP_MODEL` → `prod`.
registry 의 `path` 가 없으면 `fallback_path` 를 시도하고, 둘 다 없으면 그 문자열을 경로로 봅니다.

## 3. 새 모델 추가하기

1. 가중치를 `models/<그룹>/` 에 둠 (`.pt`/`.pth` 는 기본 `.gitignore` — `wrist_v2`, `wrist_v3` 만 예외로 추적됨)
2. `models/registry.yaml` 에 항목 추가:
   ```yaml
   my_model:
     path: models/my_group/best.pt
     backend: yolo            # yolo | rfdetr
     dataset: my_dataset
     notes: "설명"
   ```
3. `ros2 launch echo_trash_mission echo_trash.launch.py vision_model:=my_model`

새 백엔드(다른 네트워크)라면 `perceptors/` 에 `BaseSegPerceptor` 를 상속한 어댑터 하나만 추가하고 `factory.py` 에 분기 추가 — 상위 노드는 수정 불필요.

## 4. 런타임 의존성 (재확인)
`~/venvs/yolo` 에 `torch`, `ultralytics`(YOLO), `rfdetr`(RF-DETR) — [00_ENV_SETUP.md](00_ENV_SETUP.md) 4번.
첫 실행 시 `rfdetr`/`ultralytics` 가 백본 설정 파일을 인터넷에서 받을 수 있으니 처음 한 번은 네트워크가 되는 곳에서 돌려 두세요.

## 5. 그 밖의 외부 에셋 (기본 시나리오엔 불필요)
- `scripts/fetch_gripper_assets.sh` → `assets/robot/external/` (Robotiq 3F, OnRobot RG6/2FG14 등 그리퍼 비교 실험용, `isaac_sim/04_03_build_and_test_custom_grippers.py` 에서만 씀)

다음: [06_GRASP.md](06_GRASP.md)
