# Wrist v2 Synthetic Dataset — 공간 문법 설계 & 시점 다양성 검증 (발표 자료용)

> **수집 프로파일**: `replicator_collector.py --profile v2 --frames-per-group 2 --max-view-dot 0.92`  
> **규모**: 150장 (`75개 고유 배치 × 2개 비중복 시점`, `train=90 / valid=30 / test=30`, `394 instances`)  
> **QA 감사**: `leakage=0`, `flagged=1` (`tiny_mask` 1건)

---

## 1. 아파트 복도 공간 문법 (Spatial Prior Rules)

단순 랜덤 배치(v1)에서 발생한 벽 관통·소화기 중복·과다 장애물 문제를 해결하기 위해, 실제 아파트 복도 환경에 맞춘 객체별 공간 규칙을 `spatial_prior.py`에 모듈화했습니다.

| 객체 | 배치 규칙 | 스케일 & 외형 |
| :--- | :--- | :--- |
| **쓰레기 봉투 (`trash_bag`)** | 현관 수거 구역 중심(±28cm, 약간 이탈 허용), 직립/쓰러짐/인접 물체 기대기 | 폭 **30~40 cm** (10L~20L 실측 기준) |
| **소화기 (`fire_extinguisher`)** | 씬 고정 소화기 숨김 후, 문 좌/우 기준점에서 **문당 1개** + 작은 분산(±7cm) | 실물 규격 고정 |
| **택배 박스 (`parcel_box`)** | NVIDIA SimReady 단일 박스 2종(`cube`, `flat`), **0개 45% / 1개 45% / 2개 10%** | 폭 **20~50 cm** (벽면 ±15° 평행) |
| **자전거 (`bicycle`)** | 문 좌/우 벽면 평행(±10°), **생성 확률 15%**, 벽 반공간 강제(관통 0건) | 실물 길이 **1.65 m ±10%**, 5종 색상 |
| **그리퍼 (`2FGP20`)** | 실제 C자형 파란 패드 USD(`2fgp20_curved_gripper.usd`)를 D455 실측 오프셋으로 장착 | 배경(부정 샘플) 자연 학습 |

### 겉면 5% 겹침 허용 / 내부 관통 불허
- 두 물체의 실측 USD `BBoxCache` 반경 $r_1, r_2$에 대해 중심 간 거리 $d \ge (r_1 + r_2) - 0.05 \cdot \min(2r_1, 2r_2)$를 강제했습니다.
- 완전 비접촉(0%)에서는 나오지 않는 **벽·소화기·박스 밀착/기대기**를 자연스럽게 포함하면서도, 메쉬 내부 관통은 원천 차단합니다.
- **극단 경계 검증 그리드**: [extreme_preview_grid.png](file:///home/jsb/workspace/echo_trash/docs/benchmark_results/wrist_v2/extreme_preview_grid.png)

---

## 2. 시선 벡터 내적 기반 중복 시점 차단 (Viewpoint Deduplication)

### 문제 발견 (Before)
- 기존 배치당 3장 랜덤 샘플링에서는 같은 `scan` 시점이 연달아 뽑히며 시선 방향이 거의 동일한 중복 쌍(`dot >= 0.92` 18쌍, 최대 `0.961`)이 발생했습니다.

### 해결 방법 (After)
- 타겟 기준점 $\mathbf{p}_{\text{target}}$에서 카메라 $\mathbf{p}_{\text{cam}}$을 향하는 단위 시선 벡터 $\mathbf{v} = \frac{\mathbf{p}_{\text{cam}} - \mathbf{p}_{\text{target}}}{\|\mathbf{p}_{\text{cam}} - \mathbf{p}_{\text{target}}\|}$를 계산해, 같은 배치 내 이전 시점들과의 내적이 **$\mathbf{v}_1 \cdot \mathbf{v}_2 > 0.92$ (각도 차이 $< 23^\circ$)**이면 자동 기각하고 재샘플링했습니다.
- 동시에 배치당 촬영 수를 `3장 → 2장`으로 줄여, 동일 150장 예산에서 **고유 물체 배치 수를 50개 → 75개로 1.5배 확대**했습니다.

### 정량 검증 결과 (`viewpoint_stats.json`)
- **자동 기각된 중복 시점**: **40건**
- **최종 75쌍 최대 내적**: **`0.920`** (모든 쌍이 23° 이상 서로 다른 각도 확보)
- **시선 벡터 3D 분포 & 내적 히스토그램**: [viewpoint_diversity_viz.png](file:///home/jsb/workspace/echo_trash/docs/benchmark_results/wrist_v2/viewpoint_diversity_viz.png)
- **최종 GT 샘플 그리드**: [gt_sanity_grid.png](file:///home/jsb/workspace/echo_trash/docs/benchmark_results/wrist_v2/gt_sanity_grid.png)
