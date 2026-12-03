# Dataset Card — `v3`

- **Created**: 2026-12-03 17:18:17
- **Git Ref**: `feat/wrist-dataset-benchmark` @ `7e5ef5f` ([perception] RF-DETR Nano 자동 감지 연동, Door2 실프레임 검증(0.918) 및 v2 공간문법 백로그 정리)
- **Purpose**: changro_map real background + yellow zone markers + medium-strong wall/floor/light DR (360 frames)
- **Total Images**: `360` (`{'train': 248, 'valid': 56, 'test': 56}`)
- **Scene Group Leakage**: `0`
- **QA Flagged Frames**: `0` (`{}`)
- **Sample Grid**: `gt_sanity_grid.png`

## Distribution
- **Classes**: `{'trash_bag': 320, 'fire_extinguisher': 356, 'parcel_box': 119, 'bicycle': 17}`
- **Viewpoints**: `{'scan': 112, 'topdown': 148, 'tilted': 100}`
- **Clutter Tiers**: `{'tier0_isolated': 128, 'tier1_distractor': 118, 'tier2_occlusion': 48, 'tier3_empty': 66}`

## Known Issues & QA Findings
- None recorded yet.

## Next-Version Hypotheses (v+1 Improvements)
- None recorded yet.
