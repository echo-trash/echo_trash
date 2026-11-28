"""Isaac Sim Script Editor에서 실행하는 M0609 자기 충돌 기하 검사."""
import itertools
import json
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
import omni.timeline
import omni.usd
from pxr import Usd, UsdGeom, UsdPhysics
from scipy.optimize import linprog
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

ROOT = "/World/ArmComparison/M0609"
SEED = 2401
TARGET_COUNT = 24
STEP_RAD = np.deg2rad(5)
MIN_OVERLAP_M = .001


def matrix(value):
    return np.asarray(value).T


def anchor(joint, index):
    q = getattr(joint, f"GetLocalRot{index}Attr")().Get()
    result = np.eye(4)
    result[:3, :3] = Rotation.from_quat([*q.GetImaginary(), q.GetReal()]).as_matrix()
    result[:3, 3] = getattr(joint, f"GetLocalPos{index}Attr")().Get()
    return result


def points(prim):
    if prim.IsA(UsdGeom.Mesh):
        return np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get())
    if prim.IsA(UsdGeom.Cube):
        half = UsdGeom.Cube(prim).GetSizeAttr().Get() / 2
        return np.asarray(list(itertools.product((-half, half), repeat=3)))
    if prim.IsA(UsdGeom.Capsule):
        capsule = UsdGeom.Capsule(prim)
        radius = capsule.GetRadiusAttr().Get()
        half = capsule.GetHeightAttr().Get() / 2
        axis = "XYZ".index(capsule.GetAxisAttr().Get())
        # 캡슐을 내접 다면체로 표본화합니다.
        samples = []
        for latitude in np.linspace(-np.pi / 2, np.pi / 2, 9):
            for azimuth in np.linspace(0, 2 * np.pi, 16, endpoint=False):
                unit = np.array([np.cos(latitude) * np.cos(azimuth),
                                 np.cos(latitude) * np.sin(azimuth), np.sin(latitude)])
                sample = np.roll(radius * unit, axis - 2)
                sample[axis] += np.copysign(half, latitude)
                samples.append(sample)
        return np.asarray(samples)
    raise ValueError(f"지원하지 않는 충돌체 {prim.GetPath()}")


def hulls(body, cache):
    inverse = np.linalg.inv(matrix(cache.GetLocalToWorldTransform(body)))
    for prim in Usd.PrimRange(body, Usd.TraverseInstanceProxies()):
        if not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        if not UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get():
            continue
        pose = inverse @ matrix(cache.GetLocalToWorldTransform(prim))
        vertices = points(prim) @ pose[:3, :3].T + pose[:3, 3]
        hull = ConvexHull(vertices)
        yield str(prim.GetPath()), vertices[hull.vertices], hull.equations


def placed(parts, pose):
    rotation, position = pose[:3, :3], pose[:3, 3]
    for path, vertices, planes in parts:
        world = vertices @ rotation.T + position
        normals = planes[:, :3] @ rotation.T
        yield path, world.min(axis=0), world.max(axis=0), normals, planes[:, 3] - normals @ position


def overlap(left, right):
    _, lo_a, hi_a, normals_a, offsets_a = left
    _, lo_b, hi_b, normals_b, offsets_b = right
    if np.any(np.minimum(hi_a, hi_b) - np.maximum(lo_a, lo_b) <= 2 * MIN_OVERLAP_M):
        return 0.
    # 두 볼록체의 교집합에 들어가는 가장 큰 구의 반경으로 겹침을 판단합니다.
    normals = np.vstack((normals_a, normals_b))
    fit = linprog([0., 0., 0., -1.], A_ub=np.column_stack((normals, np.ones(len(normals)))),
                  b_ub=-np.r_[offsets_a, offsets_b], bounds=[(None, None)] * 3 + [(0., None)])
    return float(fit.x[-1]) if fit.success else 0.


def run(seed=SEED, target_count=TARGET_COUNT):
    if omni.timeline.get_timeline_interface().get_current_time() != 0:
        raise RuntimeError("Stop으로 초기 자세를 복원한 뒤 실행하세요.")
    stage = omni.usd.get_context().get_stage()
    cache = UsdGeom.XformCache()
    model = stage.GetPrimAtPath(ROOT + "/Model")
    tool = stage.GetPrimAtPath(ROOT + "/Tool_2FGP20")
    joints = sorted((UsdPhysics.RevoluteJoint(p) for p in Usd.PrimRange(model)
                     if p.IsA(UsdPhysics.RevoluteJoint)), key=lambda j: j.GetPrim().GetName())
    assert len(joints) == 6
    limits = np.deg2rad([(j.GetLowerLimitAttr().Get(), j.GetUpperLimitAttr().Get()) for j in joints])
    arms = [stage.GetPrimAtPath(joints[0].GetBody0Rel().GetTargets()[0])]
    arms.extend(stage.GetPrimAtPath(j.GetBody1Rel().GetTargets()[0]) for j in joints)
    links = [matrix(cache.GetLocalToWorldTransform(p)) for p in arms]
    frames = [(anchor(j, 0), np.linalg.inv(anchor(j, 1)),
               np.eye(3)["XYZ".index(j.GetAxisAttr().Get())]) for j in joints]
    start = np.array([Rotation.from_matrix(
        (np.linalg.inv(a) @ np.linalg.inv(links[i]) @ links[i + 1] @ np.linalg.inv(b))[:3, :3]
    ).as_rotvec() @ axis for i, (a, b, axis) in enumerate(frames)])
    attached = [tool.GetChild(name) for name in ("Housing", "FingerNegative", "FingerPositive")]
    offsets = [np.linalg.inv(links[-1]) @ matrix(cache.GetLocalToWorldTransform(p)) for p in attached]
    arm_parts = [list(hulls(p, cache)) for p in arms]
    tool_parts = [list(hulls(p, cache)) for p in attached]
    assert all(arm_parts) and all(tool_parts)
    rng = np.random.default_rng(seed)

    def poses(q):
        result = [links[0]]
        for angle, (a, b, axis) in zip(q, frames):
            rot = np.eye(4)
            rot[:3, :3] = Rotation.from_rotvec(axis * angle).as_matrix()
            result.append(result[-1] @ a @ rot @ b)
        return result

    if max(np.max(np.abs(a - b)) for a, b in zip(poses(start), links)) > .002:
        raise RuntimeError("시작 관절 자세와 USD 링크 변환이 일치하지 않습니다.")

    def intersections(q, excluded=()):
        link_poses = poses(q)
        for attached_parts, offset in zip(tool_parts, offsets):
            tool_shapes = list(placed(attached_parts, link_poses[-1] @ offset))
            for parts, pose in zip(arm_parts, link_poses):
                for a, b in itertools.product(tool_shapes, placed(parts, pose)):
                    if (a[0], b[0]) in excluded:
                        continue
                    radius = overlap(a, b)
                    if radius > MIN_OVERLAP_M:
                        yield {"colliders": [a[0], b[0]], "overlap_radius_m": radius}

    initial = list(intersections(start))
    initial_pairs = {tuple(hit["colliders"]) for hit in initial}
    trials = []
    for index in range(target_count):
        # 현재 자세 주변과 전체 관절 범위를 번갈아 뽑습니다.
        target = (rng.uniform(limits[:, 0], limits[:, 1]) if index % 2
                  else np.clip(start + rng.normal(0., .65, 6), limits[:, 0], limits[:, 1]))
        steps = int(np.ceil(np.max(np.abs(target - start)) / STEP_RAD))
        trial = {"target_q_rad": target.tolist(), "planned_samples": steps}
        for step in range(1, steps + 1):
            q = start + (target - start) * (step / steps)
            hit = next(intersections(q, initial_pairs), None)
            if hit:
                trial["first_overlap"] = dict(hit, step=step, q_rad=q.tolist())
                break
        trials.append(trial)
    output = Path(mkdtemp(prefix="echo-arm-collision-")) / "report.json"
    report = {"stage": stage.GetRootLayer().identifier, "robot": ROOT, "seed": seed,
              "step_rad": STEP_RAD, "start_q_rad": start.tolist(),
              "initial_overlaps": initial, "trials": trials}
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(output)
    return report


if __name__ == "__main__":
    run()
