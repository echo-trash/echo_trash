# Echo Trash — 3종 파지 플래너 공통 인터페이스 단독 검증 리포트

| 플래너 | 성공 | 파지 중심 (base_link, m) | 닫힘 Yaw | 폭 (cm) | 유효/후보 | 연산 (ms) |
| :--- | :-: | :--- | :-: | :-: | :-: | :-: |
| `vision_pick` | `True` | `[0.6776, 0.0415, 0.2953]` | `-60.37°` | `16.6` | `1/1` | `6.38` |
| `depth_3d_pca` | `True` | `[0.6812, 0.0395, 0.1394]` | `122.96°` | `24.0` | `1/40` | `8.74` |
| `pointcloud_surface` | `True` | `[0.6619, 0.0233, 0.12]` | `135.0°` | `18.9` | `156/156` | `24.38` |

## 플래너별 시각화 산출물
- `vision_pick`: `manipulation_pca_ik_reposition.png`
- `depth_3d_pca`: `planner_depth_3d_pca.png`
- `pointcloud_surface`: `planner_pointcloud_surface.png`
