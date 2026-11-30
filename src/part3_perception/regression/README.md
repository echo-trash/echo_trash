# 부분 점군 회귀 테스트

[docs/12_PARTIAL_CLOUD_GRASP_STRATEGY.md](../../../docs/12_PARTIAL_CLOUD_GRASP_STRATEGY.md) 4-1 / 4-3 구현.
Depth 카메라로 실제 얻을 수 있는 **카메라 시점 부분 점군**을 기본 입력으로 삼고, 360° GT 점군은 상한선(oracle)으로만 비교합니다.

## 구성

| 파일 | 역할 | 실행 위치 |
| :--- | :--- | :--- |
| `scenarios.py` | 에셋 × 자세 × 시점 시나리오, 다중 시점 융합 조합 정의 (`default` 40장 / `quick` 4장) | 공용 |
| `capture_regression_suite.py` | Isaac Sim 원격 PC에서 RGB / Depth / 마스크 / K / `T_base_cam` / GT 정점 캡처 후 로컬로 가져옴 | 로컬 → 원격 Isaac |
| `make_synthetic_suite.py` | Isaac 없이 타원체 근사로 같은 형식의 샘플 생성 (평가기 점검용) | 로컬 |
| `eval_partial_regression.py` | GT / raw / sym / fuse 입력별 플래너 결과를 그리퍼 기준 지표로 평가, 베이스라인 비교 | 로컬 (Isaac 불필요) |
| `baselines/` | 기준 결과 (`--save-baseline`으로 저장해 커밋) | — |

## 실행 순서

```bash
# 1) 원격 연결 확인 (4장)
python3 src/part3_perception/regression/capture_regression_suite.py --host 10.10.0.2 --port 8226 --suite quick --new-stage

# 2) 기본 스위트 캡처 (40장) → captures/regression/default/
python3 src/part3_perception/regression/capture_regression_suite.py --host 10.10.0.2 --port 8226 --suite default --new-stage

# 3) 평가 + 첫 베이스라인 저장
python3 src/part3_perception/regression/eval_partial_regression.py captures/regression/default --save-baseline

# 4) Part 3 / 플래너 수정 후 회귀 확인 (악화 시 종료 코드 1)
python3 src/part3_perception/regression/eval_partial_regression.py captures/regression/default \
    --baseline src/part3_perception/regression/baselines/default.json
```

- `--new-stage`: 빈 스테이지를 새로 열어 캡처합니다. **열려 있는 씬의 저장 안 된 변경은 사라집니다.** 빼면 현재 스테이지에 `/World/RegressionSuite`를 임시로 만들었다가 지우지만, 씬의 다른 물체가 봉투를 가릴 수 있습니다.
- 타임라인이 재생 중이면 강체 봉투가 움직이므로 캡처를 거부합니다. Stop 후 실행하세요.
- 원격 PC의 저장소 경로가 다르면 `--remote-repo`로 지정합니다 (기본 `/home/rokey/echo_trash`). 에셋 USD만 원격에 있으면 되고, 원격 브랜치는 상관없습니다.
- 에셋 방향: 에셋의 `upAxis`를 읽어 Y-up이면 X+90°로 자동으로 세우고, bbox 기준으로 바닥 접지와 XY 위치를 맞춥니다. 캡처 로그의 `bbox_cm`으로 크기와 방향이 맞는지 처음 한 번 확인하세요.

## 평가 입력 (봉투 = 에셋 × 자세 단위)

| 이름 | 내용 |
| :--- | :--- |
| `gt` | 360° 메쉬 정점 (상한선, 자기 비교라 항상 PASS여야 함) |
| `raw@<view>` | 단일 시점 부분 점군, 보정 없음 |
| `sym@<view>` | 단일 시점 + Part 3 시선 대칭·원 피팅·바닥 접지 보정 (`PointCloudGeometryProvider` 단일 시점 경로) |
| `fuse@a+b(+c)` | 다중 시점 융합 (`PointCloudGeometryProvider` 다중 시점 경로) |

## 판정 지표 (GT 대표 타겟 기준, 그리퍼 좌표)

| 지표 | 의미 | 기준 |
| :--- | :--- | :--- |
| `e_close` | GT 닫힘 축 방향 중심 오차 (GT 단면이 원형이면 수평 반경 오차) | ≤ 3 cm |
| `e_along` | 닫힘 축에 수직인 수평 오차 | ≤ 5 cm |
| `e_z` | 파지 높이 오차 | ≤ 5 cm |
| `ang` | 닫힘 축 각도 오차 (GT 단면 장/단축 비 < 1.15면 제외) | ≤ 20° |
| `w_err` | 추정 폭 − GT 폭 | ≥ −4 cm (과소추정 제한) |
| `morph` | 형태 분류 일치 | 일치 |

대표 타겟은 플래너 후보 중 보너스가 가장 큰 것입니다. 기준값은 `eval_partial_regression.py`의 `Thresholds`에서 조정합니다.

베이스라인 대비 **악화**로 보는 경우: PASS → FAIL, `e_close`가 1 cm 넘게 증가, 폭 과소추정이 2 cm 넘게 심해짐.

## 출력 (`<샘플 폴더>/report/`)

- `summary.md`: 방법 종류별 요약과 케이스별 표
- `results.csv`, `summary.json`: 전체 수치 (`summary.json`이 베이스라인 형식)
- `overview.png`: 봉투 × 방법 PASS/FAIL 격자 (칸 안 숫자는 `e_close` cm)

## 한계

- 정적 캡처라 Tier 3 변형체의 찌그러진 형태는 아직 포함하지 않습니다. 물리 시뮬레이션으로 안착시킨 상태를 USD로 스냅샷한 뒤 `AssetSpec`으로 추가하면 됩니다.
- 합성 샘플(`make_synthetic_suite.py`)은 타원체 근사라 수치가 실제 봉투와 다릅니다. 평가기 동작 확인용으로만 쓰고 베이스라인으로 저장하지 마세요.
