# Step 1: 대상 물체 3D 표면 점군 추출 어댑터 (TargetGeometryProvider)
# - 현재(시뮬 단독): USD 메쉬 정점을 다운샘플링해 AMR base_link 좌표계 기준 3D 표면 점군(Nx3, m)으로 반환
# - 추후(통합): Part 3 RGB-D 비전 노드가 발행하는 포인트 클라우드를 동일 인터페이스로 교체 가능
# - 중요: 파지 알고리즘은 USD 원점(pivot)이나 Y-up/Z-up 축을 전혀 참조하지 않고 오직 이 점군만 입력으로 사용함

from typing import Dict, Optional
import numpy as np
from pxr import Usd, UsdGeom
from scipy.spatial.transform import Rotation as _Rot


FLOOR_MARGIN_M = 0.025       # 바닥면 노이즈 제거 마진 (m) — base_link 원점(z=0, 지면) 기준
VOXEL_SIZE_M = 0.025         # 표면 점군 균일 복셀 다운샘플링 해상도 (m)
MAX_SAMPLE_POINTS = 400      # 실시간 연산 부하 방지를 위한 최대 샘플 점 개수


def _gf_mat_to_np(gf_mat) -> np.ndarray:
    """USD Gf.Matrix4d(행벡터 기준)를 표준 열벡터 기준 4x4 동차변환 행렬로 변환."""
    return np.array(gf_mat, dtype=float).T


def _pose7_to_mat(pose7: np.ndarray) -> np.ndarray:
    """PhysX 뷰의 [x, y, z, qx, qy, qz, qw] 배열을 4x4 변환 행렬로 변환."""
    T = np.eye(4, dtype=float)
    T[:3, :3] = _Rot.from_quat(pose7[3:7]).as_matrix()
    T[:3, 3] = pose7[:3]
    return T


def _voxel_downsample(pts: np.ndarray, voxel_size: float, max_pts: int) -> np.ndarray:
    """3D 점군을 격자(voxel) 단위로 균일하게 솎아내어 표면 형상을 고르게 유지."""
    if len(pts) == 0:
        return pts
    vox_idx = np.floor(pts / voxel_size).astype(np.int64)
    _, unique_indices = np.unique(vox_idx, axis=0, return_index=True)
    sampled = pts[np.sort(unique_indices)]
    if len(sampled) > max_pts:
        idx = np.linspace(0, len(sampled) - 1, max_pts, dtype=int)
        sampled = sampled[idx]
    return sampled


class TargetGeometryProvider:
    """추후 RGB-D 인식 모듈로 그대로 교체할 수 있는 타겟 3D 표면 점군 어댑터 베이스."""

    def get_points_in_base_link(self, target_name: str, T_world_base: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class UsdMeshGeometryProvider(TargetGeometryProvider):
    """Isaac Sim USD 메쉬 정점 기반 Ground-Truth 표면 점군 추출기.

    초기화 시 메쉬 정점을 강체 로컬 좌표계로 1회 캐싱·다운샘플링해 두고,
    실행 중에는 강체 월드 포즈 행렬 곱만으로 0.05ms 이내에 base_link 점군을 반환한다.
    """

    def __init__(
        self,
        stage: Usd.Stage,
        bag_prim_paths: Dict[str, str],
        bag_rigid_views: Dict[str, object],
        floor_margin_m: float = FLOOR_MARGIN_M,
        voxel_size_m: float = VOXEL_SIZE_M,
    ):
        self._views = bag_rigid_views
        self._floor_margin_m = floor_margin_m
        self._local_clouds: Dict[str, np.ndarray] = {}

        for name, rigid_path in bag_prim_paths.items():
            rigid_prim = stage.GetPrimAtPath(rigid_path)
            if not rigid_prim.IsValid():
                self._local_clouds[name] = np.zeros((0, 3), dtype=float)
                continue

            T_w_rigid_full = _gf_mat_to_np(UsdGeom.Xformable(rigid_prim).ComputeLocalToWorldTransform(0))
            # 부모 Xform의 비균일 ScaleOp(S @ R)를 완벽히 제거하고 순수 직교 회전(det=+1)만 추출 (SVD)
            U_s, _, Vt_s = np.linalg.svd(T_w_rigid_full[:3, :3])
            R_pure = U_s @ Vt_s
            if np.linalg.det(R_pure) < 0:
                U_s[:, -1] *= -1.0
                R_pure = U_s @ Vt_s
            T_w_rigid_pure = np.eye(4, dtype=float)
            T_w_rigid_pure[:3, :3] = R_pure
            T_w_rigid_pure[:3, 3] = T_w_rigid_full[:3, 3]
            T_rigid_w = np.linalg.inv(T_w_rigid_pure)

            all_local_pts = []
            for p in Usd.PrimRange(rigid_prim):
                if not p.IsA(UsdGeom.Mesh):
                    continue
                mesh = UsdGeom.Mesh(p)
                raw_pts = mesh.GetPointsAttr().Get()
                if not raw_pts or len(raw_pts) == 0:
                    continue
                pts_m = np.array(raw_pts, dtype=float)
                T_w_mesh = _gf_mat_to_np(UsdGeom.Xformable(p).ComputeLocalToWorldTransform(0))
                # 메쉬 로컬 정점 -> 월드 -> 강체 로컬 정점으로 변환 (스케일·회전 모두 반영)
                T_rel = T_rigid_w @ T_w_mesh
                pts_h = np.hstack([pts_m, np.ones((len(pts_m), 1), dtype=float)])
                pts_rigid = (T_rel @ pts_h.T).T[:, :3]
                all_local_pts.append(pts_rigid)

            if all_local_pts:
                merged = np.vstack(all_local_pts)
                # 순수 회전+이동(실제 m 크기 보존) 기준 균일 복셀 다운샘플링 수행
                pts_world0 = (T_w_rigid_pure @ np.hstack([merged, np.ones((len(merged), 1))]).T).T[:, :3]
                vox_idx = np.floor(pts_world0 / voxel_size_m).astype(np.int64)
                _, u_idx = np.unique(vox_idx, axis=0, return_index=True)
                sampled_local = merged[np.sort(u_idx)]
                if len(sampled_local) > MAX_SAMPLE_POINTS:
                    sel = np.linspace(0, len(sampled_local) - 1, MAX_SAMPLE_POINTS, dtype=int)
                    sampled_local = sampled_local[sel]
                self._local_clouds[name] = sampled_local
            else:
                self._local_clouds[name] = np.zeros((0, 3), dtype=float)

    def get_points_in_base_link(
        self,
        target_name: str,
        T_world_base: np.ndarray,
        floor_z_in_base: float = 0.0,
    ) -> np.ndarray:
        """대상 물체의 현재 3D 표면 점군을 AMR base_link 좌표계(m)로 반환."""
        pts_local = self._local_clouds.get(target_name)
        if pts_local is None or len(pts_local) == 0:
            return np.zeros((0, 3), dtype=float)

        tf7 = self._views[target_name].get_transforms().reshape(-1).astype(float)
        T_world_rigid = _pose7_to_mat(tf7)
        T_base_rigid = np.linalg.inv(T_world_base) @ T_world_rigid

        pts_h = np.hstack([pts_local, np.ones((len(pts_local), 1), dtype=float)])
        pts_base = (T_base_rigid @ pts_h.T).T[:, :3]

        # Step 1 전처리: 바닥면 노이즈(z <= floor_z + margin) 제거
        valid = pts_base[:, 2] > (floor_z_in_base + self._floor_margin_m)
        return pts_base[valid]


class PointCloudGeometryProvider(TargetGeometryProvider):
    """추후 Part 3 RGB-D 비전 노드 연동용 어댑터 스켈레톤."""

    def __init__(self, floor_margin_m: float = FLOOR_MARGIN_M, voxel_size_m: float = VOXEL_SIZE_M):
        self._floor_margin_m = floor_margin_m
        self._voxel_size_m = voxel_size_m
        self._latest_clouds_base: Dict[str, Optional[np.ndarray]] = {}

    def update_cloud_in_base_link(self, target_name: str, pts_base: np.ndarray) -> None:
        self._latest_clouds_base[target_name] = _voxel_downsample(pts_base, self._voxel_size_m, MAX_SAMPLE_POINTS)

    def update_cloud_in_world(self, target_name: str, pts_world: np.ndarray) -> None:
        """[12-01 jhk] 손목 카메라 점군(pc_scan.py)을 월드 좌표로 저장.
        재배치 후보 계산은 '차를 여기로 옮기면?' 가상 base_link 로 점군을 다시 물어봄 → 찍은 순간 차체 기준으로만 두면 틀어짐."""
        self._latest_clouds_world = getattr(self, "_latest_clouds_world", {})
        self._latest_clouds_world[target_name] = _voxel_downsample(np.asarray(pts_world, dtype=float), self._voxel_size_m, MAX_SAMPLE_POINTS)

    def get_points_in_base_link(
        self,
        target_name: str,
        T_world_base: np.ndarray,
        floor_z_in_base: float = 0.0,
    ) -> np.ndarray:
        pw = getattr(self, "_latest_clouds_world", {}).get(target_name)
        if pw is not None and len(pw):
            pts = (np.linalg.inv(T_world_base) @ np.c_[pw, np.ones(len(pw))].T).T[:, :3]   # 월드 → 요청한 base_link
        else:
            pts = self._latest_clouds_base.get(target_name)
        if pts is None or len(pts) == 0:
            return np.zeros((0, 3), dtype=float)
        return pts[pts[:, 2] > (floor_z_in_base + self._floor_margin_m)]
