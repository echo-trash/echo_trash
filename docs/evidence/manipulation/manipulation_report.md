# Echo Trash — 조작·파지 모듈(`echo_trash_manipulation`) 단독 검증 리포트

- **Case A (표준 도달 2D PCA + 수직 IK)**: `ik_ok=True`, `collision_free=True`, `min_clr=4.99 cm`
- **Case B (경계 거리 3단계 `pitch_fallback`)**: 90°(FAIL), 75°(PASS), 60°(PASS)
- **Case C (M4 베이스 재배치)**: 초기 `ik_ok=False` → 제안 자세 `[0.34, 0.095, 15.5]` → 재배치 3-포즈 IK `ik_reachable=True`

## 발표용 시각화 산출물
- 3-패널 분석 도식: `manipulation_pca_ik_reposition.png`
