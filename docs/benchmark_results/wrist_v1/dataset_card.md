# Dataset Card — `wrist_v1`

- **Created**: 2026-12-03 03:44:49
- **Git Ref**: `feat/wrist-dataset-benchmark` @ `5a1cf52` ([perception/integration] BaseSegPerceptor 추상화 및 RF-DETR-Seg-L 전 파이프라인(0% GT) 연동)
- **Purpose**: 초기 손목 D455 3시점(scan/topdown/tilted) + 4단계 Clutter Tier 기준선 데이터셋 (150장)
- **Total Images**: `150` (`{'train': 84, 'valid': 30, 'test': 36}`)
- **Scene Group Leakage**: `0`
- **QA Flagged Frames**: `4` (`{'tiny_mask': 4}`)
- **Drive Archive**: `wrist_v1_20261203_5a1cf52.tar.gz` (145.91 MB, SHA256 `fdca74332751...`)
- **Sample Grid**: `gt_sanity_grid.png`

## Distribution
- **Classes**: `{'parcel_box': 154, 'trash_bag': 147, 'fire_extinguisher': 152, 'bicycle': 39}`
- **Viewpoints**: `{'scan': 46, 'topdown': 62, 'tilted': 42}`
- **Clutter Tiers**: `{'tier1_distractor': 60, 'tier2_occlusion': 39, 'tier3_empty': 30, 'tier0_isolated': 21}`

## Known Issues & QA Findings
- 벽 반공간 클램핑 미적용으로 일부 박스·자전거가 복도 벽을 통과(wall clipping)하는 프레임 존재
- corridor_env.usd 기존 고정 장애물(문2 소화기 등) 좌표가 occupied 초기값에 미등록되어 신규 소품과 메쉬 겹침 발생
- bicycle 테스트 샘플이 2건으로 적어 4클래스 균형 부족

## Next-Version Hypotheses (v+1 Improvements)
- v2: 모든 스폰 좌표를 벽에서 (object_radius + 0.08m) 이상 복도 안쪽(+inward)으로 클램핑해 벽 관통 0건 달성
- v2: 씬 로드 시 /World/Corridor_All/Obstacles/* 기존 고정 장애물 바운딩 박스를 occupied에 사전 등록해 메쉬 관통 0건 달성
- v2: 400장 규모 확대 + scan 원거리 및 bicycle 비중 보강 + YOLO 60~80 epoch 연장 학습
