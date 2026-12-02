# 10. 인식 모듈 데이터셋 버전 관리 · 검수 · 4모델 벤치마크 가이드

> **패키지**: `src/echo_trash_perception/` (`ros2 pkg create` 기반 정식 ROS 2 모듈)  
> **목적**: 대용량 합성 데이터셋을 Git에 직접 올리지 않고도 **버전별 데이터셋 특성 · 검수 결함 · 개선 가설 · 4모델 성능 변화**를 Git 커밋/브랜치 단위로 100% 추적하고, 발표·보고서 근거 자료로 즉시 활용하기 위한 표준 운영 규약입니다.

---

## 1. Git vs 외부 스토리지(Google Drive) 분리 관리 구조

대용량 이미지/체크포인트(`datasets/`, `runs/`)는 `.gitignore`로 제외하고, **가벼운 메타데이터·샘플 그리드·QA 요약·벤치마크 리포트**만 Git(`docs/benchmark_results/`)에 추적합니다.

| 구분 | 저장 위치 | Git 추적 | 내용 |
| :--- | :--- | :---: | :--- |
| **데이터셋 본체** | `datasets/wrist_v<N>/` | ❌ (`.gitignore`) | 원본 RGB, `coco/`, `yolo/`, `truth/`, `qa_gallery.html` |
| **Drive 백업 아카이브** | `datasets/archives/wrist_v<N>_<YYYYMMDD>_<git_sha>.tar.gz` | ❌ (Drive 업로드) | 버전·날짜·커밋 SHA가 파일명에 박힌 압축본 + SHA256 |
| **학습 체크포인트/로그** | `runs/wrist_v<N>/{yolo,rfdetr_nano}/` | ❌ (`.gitignore`) | `best.pt`, `checkpoint_best_ema.pth`, `results.csv`, `metrics.csv` |
| **버전별 메타 & 시각 증거** | `docs/benchmark_results/wrist_v<N>/` | ✅ **Git 추적** | `dataset_card.md/.json`, `gt_sanity_grid.png`, `BENCHMARK_REPORT.md`, 차트 4종, GT 포함 비교 그리드 |
| **전체 누적 레지스트리** | `docs/benchmark_results/dataset_registry.json`<br>`docs/benchmark_results/benchmark_history.csv` | ✅ **Git 추적** | v1 → v2 → v3 전 버전의 데이터 특성·결함·성능 이력 누적 |

> **왜 이렇게 관리하나요?**  
> Git 커밋 로그와 `dataset_card.md`만 봐도 *"v1에서 벽 관통·고정 소화기 겹침 결함을 발견 → v2에서 반공간 클램핑과 고정 장애물 사전 등록으로 해결 → 그 결과 탑다운/Macro F1이 어떻게 변했는지"*를 샘플 이미지(`gt_sanity_grid.png`)와 함께 언제든 복기·발표할 수 있으며, 실제 재학습이 필요하면 파일명의 `<git_sha>`로 Drive 아카이브를 정확히 매칭해 복원할 수 있습니다.

---

## 2. 핵심 의사결정 근거 (ADR 1~5)

1. **ADR-1 (실전 손목 시점 신규 수집)**: 기존 팀 RF-DETR-Seg-L 모델이 1단계 대각선(`conf=0.627`)에서는 성공했으나 2단계 수직 탑다운(`conf=0.163`)에서 실패(90° 회전 시 `0.380`). 시점·회전 도메인 갭이 실패의 직접 원인임을 정량 확인.
2. **ADR-2 (Isaac Sim Headless Replicator)**: `omni.replicator.core` + `instance_segmentation`으로 150장 ~30초 만에 픽셀 단위 100% 정확한 마스크를 자동 추출하며, 단일 수집으로 **COCO + YOLO-Seg + Truth NPZ** 3포맷을 동시 생성.
3. **ADR-3 (Nano급 4모델 공정 비교)**: 실시간 제어 예산 하에서 `YOLOv8n-seg`, `YOLO11n-seg`, `YOLO26n-seg`, `RF-DETR-Seg-Nano`를 동일 Train/Val/Test split과 동일 평가 코드(`BaseSegPerceptor`)로 비교.
4. **ADR-4 (Data-Centric 반복 사이클: v1 150장 → v2 → v3)**: 소규모로 먼저 파이프라인·라벨 결함을 검증한 뒤 취약 구간을 타겟 보강하고 버전별 성장 곡선을 누적 기록.
5. **ADR-5 (4클래스 명시적 라벨링)**: `trash_bag` 1클래스 대신 `parcel_box`, `fire_extinguisher`, `bicycle`을 명시적 클래스로 학습해 Hard Negative 결정 경계 확보(오탐 차단) + 인접 경계 정밀도 향상(3D 점군 mask bleeding 방지) + 추가 라벨링 비용 0원.

---

## 3. 표준 1사이클 실행 절차 (v1 → v2 → v3)

### ① Headless Replicator 수집
```bash
/home/jsb/isaacsim/python.sh \
  src/echo_trash_perception/echo_trash_perception/dataset/replicator_collector.py \
  --out datasets/wrist_v2 --num-frames 400 --seed 102
```

### ② 자동 QA 감사 + 브라우저 육안 검수 *(학습 전 필수 게이트)*
```bash
PYTHONPATH=src/echo_trash_perception python3 \
  src/echo_trash_perception/echo_trash_perception/dataset/qa_auditor.py \
  --dataset datasets/wrist_v2
xdg-open datasets/wrist_v2/qa_gallery.html   # 브라우저에서 Flagged / 시점 / Tier별 필터링 검수
```

### ③ Dataset Card 기록 + Google Drive 백업용 압축 아카이브 생성
```bash
PYTHONPATH=src/echo_trash_perception python3 \
  src/echo_trash_perception/echo_trash_perception/dataset/dataset_card.py \
  --dataset datasets/wrist_v2 \
  --docs-dir docs/benchmark_results/wrist_v2 \
  --registry docs/benchmark_results/dataset_registry.json \
  --repo-root . \
  --version wrist_v2 \
  --purpose "벽 반공간 클램핑 및 기존 고정 장애물 사전 등록 적용판 (400장)" \
  --archive-dir datasets/archives
```

### ④ 4모델 학습 & 동일 Test셋 평가 & 발표 리포트 생성
- YOLO 3종: `train_yolo.py --data datasets/wrist_v2/yolo/data.yaml --out runs/wrist_v2/yolo`
- RF-DETR-Seg-Nano: `train_rfdetr.py --coco datasets/wrist_v2/coco --out runs/wrist_v2/rfdetr_nano --variant nano`
- 모델별 평가: `benchmark_runner.py`
- 리포트/차트/GT 포함 6열 비교 그리드: `report_generator.py --dataset-dir datasets/wrist_v2 --runs-dir runs/wrist_v2`

### ⑤ 단위 테스트 검증 (Isaac Sim / GPU 불필요)
```bash
colcon build --symlink-install --packages-select echo_trash_perception
source install/setup.bash
pytest -v src/echo_trash_perception/test/test_*.py
```

---

## 4. 현재 완료 현황 및 다음 작업 계획 (Backlog)

### ✅ 완료 (v1 기준선, `feat/wrist-dataset-benchmark`)
- `echo_trash_perception` ROS 2 패키지 구축 + 단위 테스트 7/7 통과 (`0.50s`)
- Headless Replicator v1(150장, `train=84/valid=30/test=36`) 수집 · QA 갤러리 · Drive 백업 아카이브(`wrist_v1_20261203_5a1cf52.tar.gz`) 완료
- 4종 Nano 베이스 모델 학습 & 동일 Test셋 비교 완료:
  - `rfdetr-seg-nano`: `trash_bag F1 = 94.44%`, `topdown F1 = 96.77%`, `4-Class Macro F1 = 91.47%`, `14.3 ms (69.8 FPS)`
  - `yolo11n-seg`: `trash_bag F1 = 94.12%` (`P=100%`), `10.4 ms (96.0 FPS)`, `5.8 MB`
- **실전 Door 2 실패 프레임 검증**: 기존 `RF-DETR-Seg-L` 실패 프레임(`conf=0.163`)에서 신규 `rfdetr-seg-nano`가 **`trash_bag conf = 0.918`**로 즉시 통과 확인 (`perception_rfdetr.py`에 Nano/Small/Medium/Large 자동 감지 반영 완료)

### 📋 다음 작업 (v2 → v3 → 실주행 통합)
1. **v2 수집기 공간 문법(Spatial Prior) 개편 (`replicator_collector.py`)**:
   - **객체별 아파트 복도 공간 규칙 적용**:
     - `trash_bag`: 현관 수거 구역 중심(±20cm) 배치, 다중 봉투는 나란히 정렬
     - `parcel_box`: 현관 좌/우 벽면(`side ±0.35~0.75m`)에 벽과 평행(±15°) 배치
     - `fire_extinguisher`: `corridor_env.usd` 기존 고정 소화기만 유지(문 앞 추가 랜덤 스폰 제거)
     - `bicycle`: 현관문을 막지 않고 벽면에 바짝 붙여 평행(±10°) 직립 배치
   - **실측 USD `BBoxCache` XY 반경 충돌 검사**: 모든 에셋(묶음 택배 상자 등)과 씬 고정 장애물의 실제 바운딩 박스 반경을 적용해 메쉬 겹침 0건 보장
   - **현실적 Tier 비율 조정**: `Tier 0 (봉투 단독 40%)` / `Tier 1 (봉투 + 벽면 장애물 1종 30%)` / `Tier 2 (다중 봉투·인접 가림 15%)` / `Tier 3 (빈 구역·장애물만 15%)`
   - **그리퍼 하단 오탐 방지**: `bicycle`로 오탐되는 그리퍼 손가락 영역이 부정 샘플로 자연 학습되도록 다양한 배경 프레임 보강
2. **v2 변인 통제 비교 실험 (동일 150장)**:
   - v1(150장) vs v2(동일 150장, 공간 문법 + 겹침 0건)로 **순수 데이터 품질 개선 효과** 정량 비교 (`[GT]` + 4모델 5열 비교 그리드)
   - `qa_gallery.html` 육안 검수 후 `dataset_card.md` + Drive 아카이브 박제
3. **v3 데이터 스케일링 (400~500장) + YOLO 에폭 연장(60~80 epoch)**:
   - 품질 검증된 v2 수집기로 규모만 확대해 **순수 데이터 스케일링 효과** 검증 및 최종 모델 선정
4. **0% GT 실주행 E2E 검증 & `main` 병합**:
   - 우승 모델(`rfdetr-seg-nano` / `yolo11n-seg`)로 복도 3개 호수(`doors:="3 2 1"`) 0% GT E2E 완주 확인 후 `main` 통합

