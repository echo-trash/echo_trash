# Echo Trash — 모듈별 단위테스트·시각화·발표자료 인덱스

팀원들이 발표자료 제작 시 바로 활용할 수 있도록 **각 모듈의 단위테스트(Mock 포함) 결과물, 시각화 이미지, 실환경 주행/인지/파지 증거**를 한곳에 정리한 인덱스입니다.

---

## 1. 인지 모듈 (`perception/`)
- **상주 노드 지연 단축 차트 (~92×)**: [`perception/latency_before_vs_after.png`](perception/latency_before_vs_after.png)
- **손목 카메라 Mock 3모드 추론 결과 그리드**: [`perception/grid_perception_node.png`](perception/grid_perception_node.png)
- **개별 프레임 오버레이 (8장)**: `perception/vis/*_overlay.png`
- **단위테스트 리포트**: [`perception/perception_node_report.md`](perception/perception_node_report.md) ([JSON](perception/perception_node_report.json))

---

## 2. 조작·파지 모듈 (`manipulation/`)
### 2-1. 모듈화 3종 파지 플래너 단위테스트 시각화
- **운영 `vision_pick` (2D PCA + IK + REPOSITION)**: [`manipulation/manipulation_pca_ik_reposition.png`](manipulation/manipulation_pca_ik_reposition.png)
- **`depth_3d_pca` (3D PCA + 3D Approach Fan 부채꼴 & 2-Box OBB)**: [`manipulation/planner_depth_3d_pca.png`](manipulation/planner_depth_3d_pca.png)
- **`pointcloud_surface` (3D 점수 컬러링 슬라이스 + Polar 극좌표 폭/점수)**: [`manipulation/planner_pointcloud_surface.png`](manipulation/planner_pointcloud_surface.png)
- **단위테스트 리포트**: [`manipulation/grasp_planners_unit_report.md`](manipulation/grasp_planners_unit_report.md), [`manipulation/manipulation_report.md`](manipulation/manipulation_report.md)

### 2-2. 쓰레기 봉투 오버레이 & 3D 점군(Point Cloud) 캡처 (`manipulation/captures_viz/`)
- **RGB-D 정렬 오버레이**: [`manipulation/captures_viz/m1_rgb_depth_alignment_overlay.png`](manipulation/captures_viz/m1_rgb_depth_alignment_overlay.png)
- **M1~M3 파이프라인 종합 리포트**: [`manipulation/captures_viz/m1_m2_m3_viz_report.png`](manipulation/captures_viz/m1_m2_m3_viz_report.png)
- **쓰레기 봉투별 파지 오버레이**: [`report_trashbag_00.png`](manipulation/captures_viz/report_trashbag_00.png), [`report_trashbag_03.png`](manipulation/captures_viz/report_trashbag_03.png)
- **2D PCA 단위 리포트**: [`manipulation/captures_viz/step1_tactile_2dpca_report.png`](manipulation/captures_viz/step1_tactile_2dpca_report.png)
- **Depth → 3D Point Cloud 프리뷰**: [`manipulation/captures_viz/part3_depth_to_pc_preview.png`](manipulation/captures_viz/part3_depth_to_pc_preview.png)
- **GT vs Partial Point Cloud 플래너 비교**: [`manipulation/captures_viz/part3_gt_vs_partial_planner.png`](manipulation/captures_viz/part3_gt_vs_partial_planner.png)

---

## 3. 주행 모듈 (`navigation/`)
- **Live AMCL 복도 궤적 오버레이**: [`navigation/corridor_trajectory_overlay.png`](navigation/corridor_trajectory_overlay.png)
- **Dual-AMR 편대 간격 프로파일 (평균 1.18m)**: [`navigation/formation_gap_profile.png`](navigation/formation_gap_profile.png)
- **주행 리포트 & 실측 CSV**: [`navigation/navigation_report.md`](navigation/navigation_report.md), [`navigation/live_odom.csv`](navigation/live_odom.csv)

---

## 4. 미션·FSM 모듈 (`mission/`)
- **Mock E2E FSM 상태 전이 타임라인**: [`mission/mission_fsm_timeline.png`](mission/mission_fsm_timeline.png)
- **FSM 단위테스트 리포트**: [`mission/mission_fsm_report.md`](mission/mission_fsm_report.md) ([JSON](mission/mission_fsm_report.json))

---

## 5. 아키텍처·시나리오·설계 결정 문서 (`docs/architecture/`)
- [시스템 아키텍처 (`01_SYSTEM_ARCHITECTURE.md`)](../architecture/01_SYSTEM_ARCHITECTURE.md)
- [서비스 시나리오 & 데모 스토리보드 (`02_SCENARIO_FLOWCHART.md`)](../architecture/02_SCENARIO_FLOWCHART.md)
- [설계 결정 ADR-01~11 (`03_DESIGN_DECISIONS.md`)](../architecture/03_DESIGN_DECISIONS.md)
