# Echo Trash — 상주 인지 노드 단독 검증 리포트

- **모델**: `prod` (`rfdetr`, `rfdetr_nano.pth`)
- **신뢰도 임계값**: `0.70`
- **워밍업 후 평균 순수 추론**: `25.8 ms` / **ROS 서비스 왕복(RTT)**: `36.7 ms`
- **디버그 토픽(`/echo_trash/yolo/image_annotated`) 수신**: `4` 프레임
- **Mock 카메라 `detect_3d` 결과**: `found=True`, `conf=0.96`, `world_xy=[-0.162, -0.851]`, `n_pts=13474`, `infer_ms=25.5`

## 발표용 시각화 산출물
- 2×2 오버레이 그리드: `grid_perception_node.png`
- Before/After 지연 비교 차트: `latency_before_vs_after.png`

## 샘플별 추론 결과 (`mode=infer_image`)
| # | 이미지 | 검출 수 | 추론(ms) | RTT(ms) | 검출 요약 |
| :-: | :--- | :-: | :-: | :-: | :--- |
| 0 | `001_door3_154320.png` | 1 | 1292.0 | 1305.3 | fire_extinguisher(0.91) |
| 1 | `006_corridor_154331.png` | 6 | 37.3 | 51.4 | parcel_box(0.92), parcel_box(0.90), parcel_box(0.88), parcel_box(0.87), parcel_box(0.87), parcel_box(0.72) |
| 2 | `012_door2_154350.png` | 0 | 25.8 | 35.5 | - |
| 3 | `017_door2_154403.png` | 1 | 23.8 | 37.0 | trash_bag(0.96) |
| 4 | `023_door3_154452.png` | 0 | 20.8 | 29.4 | - |
| 5 | `028_door3_154509.png` | 1 | 25.8 | 35.6 | trash_bag(0.97) |
| 6 | `036_door3_154547.png` | 3 | 22.8 | 35.6 | fire_extinguisher(0.95), fire_extinguisher(0.90), parcel_box(0.83) |
| 7 | `042_door3_154559.png` | 0 | 24.6 | 32.4 | - |
