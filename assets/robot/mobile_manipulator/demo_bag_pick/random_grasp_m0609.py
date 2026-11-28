import builtins,asyncio,json,traceback
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
import omni.usd,omni.timeline,omni.kit.app,omni.physics.tensors
from pxr import Gf,Sdf,Usd,UsdGeom,UsdPhysics,PhysxSchema,PhysicsSchemaTools
import omni.physx
stage=omni.usd.get_context().get_stage()
timeline=omni.timeline.get_timeline_interface()
app=omni.kit.app.get_app()
from tempfile import gettempdir

PREP_REPLAN_DISTANCE_M = .025
PREP_REPLAN_ANGLE_RAD = np.deg2rad(10)
MAX_PREP_REPLANS = 4
EXTRA_INSERTION_M = .04
INSERTION_STEP_M = .005
INSERTION_SETTLE_FRAMES = 8
MIN_CAPTURE_DEPTH_M = .025
MAX_BAG_PUSH_M = .03
SIDE_CONTACT_N = 15.0
READY_STANDOFF_M = .15
READY_CLEARANCE_M = .18
HOUSING_FORCE_LIMIT_N = 20.
HOUSING_FORCE_FRAMES = 4
TRAY_MAX_PENETRATION_M = .003
MAX_CHASSIS_SHIFT_M = .025
TRAY_DROP_CLEARANCE_M = .035
def bag_size(bag):
    """시험 봉투의 USD 형상에서 현재 외형 치수를 읽습니다."""
    model=bag if bag.GetName()=="TiedBagModel" else bag.GetChild("TiedBagModel")
    if not model:
        raise RuntimeError("시험 봉투 형상을 찾지 못했습니다.")
    cache=UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "proxy"])
    return cache.ComputeRelativeBound(model, bag).ComputeAlignedRange().GetSize()


def mat(pos,quat):
    m=np.eye(4); m[:3,:3]=Rotation.from_quat(quat).as_matrix(); m[:3,3]=pos
    return m
def anchor(j,n):
    q=getattr(j,f"GetLocalRot{n}Attr")().Get()
    return mat(getattr(j,f"GetLocalPos{n}Attr")().Get(),[*q.GetImaginary(),q.GetReal()])
def rigid_pose(view):
    p=view.get_transforms()[0]
    return mat(p[:3],p[3:])
async def run(label,sim,*,ready_only=False,direct_grasp=False,from_current_pose=False,place_on_tray=False,resume_grasp=False):
    data={}
    out=Path(gettempdir()) / "echo_corridor_m0609_pick.json"
    try:
        bag_path="/World/test_bags/bag20L/TiedBagModel"
        contacts=[]
        tray_contacts=[]
        blocking_tray_contact=None
        def record(headers, points):
            nonlocal blocking_tray_contact
            for h in headers:
                actors=[str(PhysicsSchemaTools.intToSdfPath(i)) for i in (h.actor0,h.actor1)]
                shapes=[str(PhysicsSchemaTools.intToSdfPath(i)) for i in (h.collider0,h.collider1)]
                if (any(path.startswith("/World/tray_amr/") for path in actors)
                        and any(path.startswith("/World/arm_amr/m0609_2fgp20/") for path in actors)
                        and h.num_contact_data):
                    samples=points[h.contact_data_offset:h.contact_data_offset+h.num_contact_data]
                    point=min(samples,key=lambda sample:sample.separation)
                    event={
                            "actors":actors,"colliders":shapes,
                            "point_m":list(point.position),
                            "separation_m":float(point.separation),
                            "timeline_s":timeline.get_current_time(),
                            "step":data.get(label,{}).get("step"),
                    }
                    if len(tray_contacts)<12:
                        tray_contacts.append(event)
                    if point.separation < -TRAY_MAX_PENETRATION_M:
                        blocking_tray_contact=event
                if bag_path in actors or "/World/arm_amr/m0609_2fgp20/Model/" in ' '.join(actors):
                    if shapes not in contacts and len(contacts)<30: contacts.append(shapes)
        subscription=omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(record)
        for direction in (1,):
            r=data[label]={}
            try:
                root="/World/arm_amr/m0609_2fgp20"
                model=root+"/Model"
                tool=root+"/Tool_2FGP20"
                joints=[UsdPhysics.RevoluteJoint(p) for p in Usd.PrimRange(stage.GetPrimAtPath(model)) if p.IsA(UsdPhysics.RevoluteJoint)]
                assert len(joints)==6
                ordered=[]
                remaining=list(joints)
                targets1={j.GetBody1Rel().GetTargets()[0] for j in joints}
                current=next(j for j in remaining if j.GetBody0Rel().GetTargets()[0] not in targets1)
                while remaining:
                    ordered.append(current)
                    remaining.remove(current)
                    if remaining:
                        current=next(j for j in remaining if j.GetBody0Rel().GetTargets()[0]==current.GetBody1Rel().GetTargets()[0])
                joints=ordered
                art=next(p for p in Usd.PrimRange(stage.GetPrimAtPath("/World/arm_amr/base_link")) if p.HasAPI(UsdPhysics.ArticulationRootAPI))
                robot=sim.create_articulation_view(str(art.GetPath()))
                assert robot.count==1
                names=list(robot.shared_metatype.dof_names)
                arm=[names.index(j.GetPrim().GetName()) for j in joints]
                fingers=[names.index(n+"Slide") for n in ("FingerNegative","FingerPositive")]
                idx=np.array([0],np.int32)
                targets=robot.get_dof_positions().copy()
                def cmd():
                    robot.set_dof_position_targets(targets,idx)
                base_view=sim.create_rigid_body_view(str(joints[0].GetBody0Rel().GetTargets()[0]))
                chassis_view=sim.create_rigid_body_view("/World/arm_amr/base_link")
                base=rigid_pose(base_view)
                actual_wrist=sim.create_rigid_body_view(str(joints[-1].GetBody1Rel().GetTargets()[0]))
                actual_tool=sim.create_rigid_body_view(tool+"/Housing")
                tool_offset=np.linalg.inv(rigid_pose(actual_wrist))@rigid_pose(actual_tool)
                frames=[(anchor(j,0),np.linalg.inv(anchor(j,1)),np.eye(3)["XYZ".index(j.GetAxisAttr().Get())]) for j in joints]
                def fk(q):
                    p=base.copy()
                    for angle,(a,b,axis) in zip(q,frames):
                        m=np.eye(4); m[:3,:3]=Rotation.from_rotvec(axis*angle).as_matrix()
                        p=p@a@m@b
                    return p@tool_offset
                obj=sim.create_rigid_body_view(bag_path)
                def position(body): return body.get_transforms()[0,:3].copy()
                initial=position(obj)
                r["start"]=initial.tolist()
                # 몸통 충돌 메시의 중심을 강체 좌표에 기록합니다.
                # 메시만 옮겼을 때도 떨어져 있는 매듭이나 이전 강체 원점을 목표로 삼지 않습니다.
                size=np.array([.27,.27,.45],dtype=float)
                bag_prim=stage.GetPrimAtPath(bag_path)
                body_mesh=stage.GetPrimAtPath(f"{bag_path}/Bag_body/Bag_body")
                if not body_mesh or not body_mesh.HasAPI(UsdPhysics.CollisionAPI):
                    raise RuntimeError("봉투 몸통 충돌 메시를 찾을 수 없습니다.")
                bag_bounds=UsdGeom.BBoxCache(Usd.TimeCode.Default(),["default","render"])
                body_bounds=bag_bounds.ComputeWorldBound(body_mesh).ComputeAlignedRange()
                if body_bounds.IsEmpty():
                    raise RuntimeError("봉투 몸통의 경계가 비어 있습니다.")
                authored_pose=UsdGeom.Xformable(bag_prim).ComputeLocalToWorldTransform(0).RemoveScaleShear()
                local_center=np.asarray(authored_pose.GetInverse().Transform(body_bounds.GetMidpoint()))
                r["target_mesh_path"]=str(body_mesh.GetPath())
                r["grasp_center_m"]=(rigid_pose(obj)@np.r_[local_center,1.])[:3].tolist()
                q=targets[0,arm].astype(float)
                r["tool_fk_error_m"]=float(np.linalg.norm(fk(q)[:3,3]-rigid_pose(actual_tool)[:3,3]))
                assert r["tool_fk_error_m"]<.035,"joint kinematics do not match"
                # 로봇 전방(+X)에서 수평으로 접근합니다.
                orientation=Rotation.from_euler("z",90,degrees=True).as_matrix()
                # 손가락 사이 중심을 실물 패드가 있는 높이로 맞춘다.
                bbox_cache=UsdGeom.BBoxCache(Usd.TimeCode.Default(),["default","render","proxy"])
                finger_bounds=[]
                for side in ("FingerNegative","FingerPositive"):
                    finger_prim=stage.GetPrimAtPath(f"{tool}/{side}/CustomFinger")
                    bounds=bbox_cache.ComputeRelativeBound(finger_prim,stage.GetPrimAtPath(tool+"/Housing")).ComputeAlignedRange()
                    finger_bounds.append((np.asarray(bounds.GetMin()),np.asarray(bounds.GetMax())))
                grasp_offset=np.mean([(lo+hi)*.5 for lo,hi in finger_bounds],axis=0)
                r["finger_center_offset_housing_m"]=grasp_offset.tolist()
                def solve(point, seed, tool_rotation=orientation, local_only=False):
                    # USD 핑거 패드 바운드에서 접촉면 중심을 읽어 하우징 IK 목표로 변환합니다.
                    # 고정 0.295 m 오프셋은 실제 패드 중심(약 0.24 m)보다 길어 목표를 밀어냅니다.
                    goal=np.array(point)-tool_rotation@grasp_offset
                    def pose_error(a):
                        m=fk(a)
                        return m[:3,3]-goal,Rotation.from_matrix(tool_rotation.T@m[:3,:3]).as_rotvec()
                    def err(a):
                        position_error,rotation_error=pose_error(a)
                        return np.r_[position_error,.4*rotation_error]
                    # 연속 접근에서는 이전 해 주변의 작은 관절 변화도 시도해 특이점에서 빠져나옵니다.
                    guesses=[seed]
                    for joint_index in range(6):
                        for delta in (-.18,.18):
                            guess=seed.copy(); guess[joint_index]+=delta; guesses.append(guess)
                    if not local_only:
                        # M0609C의 기존 낮은 파지 기준 자세도 시작값으로 사용합니다.
                        guesses.extend([np.deg2rad([0,121,35,0,24,180]),
                                        np.deg2rad([0,121,35,0,24,-180]),
                                        np.zeros(6),[0,-1.4,1.6,-1.7,1.5,0],
                                        [2.9,-1.2,1.6,-1.7,1.5,0],[-2,-.7,-1.4,1,1.5,0]])
                    limits=robot.get_dof_limits()[0,arm]
                    sol=[]
                    for index,guess in enumerate(guesses):
                        result=least_squares(err,np.clip(guess,limits[:,0],limits[:,1]),
                                             bounds=(limits[:,0],limits[:,1]),max_nfev=100)
                        position_error,rotation_error=pose_error(result.x)
                        if np.linalg.norm(position_error)<.008 and np.linalg.norm(rotation_error)<np.deg2rad(8):
                            candidate=result.x
                            if np.all(candidate>=limits[:,0]) and np.all(candidate<=limits[:,1]):
                                if local_only and np.max(np.abs(candidate-seed))>.22:
                                    continue
                                if local_only and index==0:
                                    return candidate
                                sol.append(candidate)
                    assert sol, f"IK unavailable for {point}"
                    return min(sol,key=lambda v:np.linalg.norm(v-seed))

                def plan_ready_reach(center, current_q, bag_half_height):
                    # 그리퍼 방향을 하나로 고정하지 않고 봉투 앞·위까지 팔을 뻗습니다.
                    offset = center[:2] - base[:2,3]
                    distance = np.linalg.norm(offset)
                    if distance <= READY_STANDOFF_M:
                        return None
                    forward = offset / distance
                    reach = distance - READY_STANDOFF_M
                    clearance_z = center[2] + bag_half_height + READY_CLEARANCE_M
                    target = np.r_[base[:2,3] + forward * reach, clearance_z]
                    lower, upper = robot.get_dof_limits()[0,arm].astype(float).T

                    def error(q):
                        housing = fk(q)
                        tcp = housing[:3,3] + housing[:3,:3] @ grasp_offset
                        toward_bag = center - tcp
                        toward_bag /= max(np.linalg.norm(toward_bag), 1e-6)
                        return np.r_[tcp-target, .08*(housing[:3,0]-toward_bag),
                                     .012*(q-current_q)]

                    starts = [current_q]
                    for shoulder_delta in np.deg2rad((-55.,55.)):
                        seed = current_q.copy()
                        seed[1] += shoulder_delta
                        starts.append(seed)
                    best = None
                    best_score = np.inf
                    for seed in starts:
                        result = least_squares(error,np.clip(seed,lower,upper),
                                               bounds=(lower,upper),max_nfev=90)
                        score = np.linalg.norm(error(result.x))
                        if score < best_score:
                            best,best_score = result.x,score
                    housing = fk(best)
                    tcp = housing[:3,3] + housing[:3,:3] @ grasp_offset
                    if tcp[2] < clearance_z-.05 or np.linalg.norm(tcp[:2]-target[:2])>.15:
                        return None
                    r["ready_target_m"] = target.tolist()
                    r["ready_planned_tcp_m"] = tcp.tolist()
                    r["ready_joint_goal_rad"] = best.tolist()
                    return best

                def plan_approach(grasp_center, q):
                    # IK 목표점은 로봇 쪽에서 봉투 중심을 향하는 직선 위에 둡니다.
                    ray=grasp_center-base[:3,3]
                    ray[2]=0.0
                    distance_xy=np.linalg.norm(ray)
                    if distance_xy<1e-6:
                        raise RuntimeError("봉투와 팔 베이스의 수평 위치가 같아 접근 방향을 정할 수 없습니다.")
                    direct=ray/distance_xy
                    yaw=np.arctan2(direct[1],direct[0])
                    grasp_goal=grasp_center.copy()
                    r["approach_candidates"]=[]
                    up=np.array([0.,0.,1.])
                    r["approach_mode"]="top_first"
                    # 먼저 그리퍼를 아래로 향하게 해 봉투의 윗몸통을 감쌉니다.
                    # 벽과의 배치에 따라 개폐축의 수평 방향을 바꿔 시도합니다.
                    for yaw_offset_deg in (0,90,-90,180):
                        heading=Rotation.from_euler("z",yaw+np.deg2rad(yaw_offset_deg))
                        rotation=(heading*Rotation.from_euler("y",90,degrees=True)).as_matrix()
                        point=grasp_center+up*.075
                        candidate={"mode":"top_down","yaw_offset_deg":yaw_offset_deg}
                        r["approach_candidates"].append(candidate)
                        try:
                            seed=solve(point,q,rotation)
                            reverse_path=[seed]
                            for height in np.linspace(.015,.24,16):
                                seed=solve(point+up*height,seed,rotation,local_only=True)
                                reverse_path.append(seed)
                        except AssertionError as exc:
                            candidate["failure"]=str(exc)
                            continue
                        r["approach_mode"]="top_down"
                        r["grasp_target_m"]=point.tolist()
                        r["approach_axis_world"]=(-up).tolist()
                        return (seed,seed,list(reversed(reverse_path[:-1]))),-up,rotation,point-grasp_center

                    # 상부에서 몸통 옆면을 감싸는 자세도 측면 진입보다 먼저 시도합니다.
                    car=rigid_pose(chassis_view)
                    forward=car[:3,0].copy()
                    forward[2]=0.
                    forward/=np.linalg.norm(forward)
                    rotation=np.column_stack((forward,np.cross(up,forward),up))
                    point=grasp_center-up*.07+forward*(.015+grasp_offset[0]-.295)
                    candidate={"mode":"vertical_side_grasp"}
                    r["approach_candidates"].append(candidate)
                    try:
                        seed=solve(point,q,rotation)
                        reverse_path=[seed]
                        for height in np.linspace(.015,.45,30):
                            seed=solve(point+up*height,seed,rotation,local_only=True)
                            reverse_path.append(seed)
                    except AssertionError as exc:
                        candidate["failure"]=str(exc)
                    else:
                        r["approach_mode"]="vertical_side_grasp"
                        r["grasp_target_m"]=point.tolist()
                        r["approach_axis_world"]=(-up).tolist()
                        return (seed,seed,list(reversed(reverse_path[:-1]))),forward,rotation,point-grasp_center

                    r["approach_mode"]="side_fallback"
                    # 파지 가능한 깊이의 해부터 찾고 같은 자세로 바깥쪽 경로를 역산합니다.
                    for yaw_deg,pitch_deg in ((0,0),(0,20),(0,35),(-25,20),(25,20),
                                              (-25,0),(25,0),(-40,30),(40,30)):
                        orientation=(Rotation.from_euler("z",yaw+np.deg2rad(yaw_deg))
                                     *Rotation.from_euler("y",np.deg2rad(pitch_deg))).as_matrix()
                        axis=orientation[:,0]
                        candidate={"yaw_offset_deg":yaw_deg,"pitch_deg":pitch_deg}
                        r["approach_candidates"].append(candidate)
                        for end_distance in (0.,.045):
                            point=grasp_goal-axis*end_distance
                            try:
                                seed=solve(point,q,orientation)
                            except AssertionError:
                                candidate["failure"]="capture IK"
                                continue
                            reverse_path=[seed]
                            # 직선 구간의 모든 IK가 이어지는 후보만 실행합니다.
                            for distance in np.arange(end_distance+.015,.27,.015):
                                try:
                                    seed=solve(grasp_goal-axis*distance,seed,orientation,local_only=True)
                                except AssertionError:
                                    break
                                reverse_path.append(seed)
                            entry_distance=end_distance+.015*(len(reverse_path)-1)
                            if entry_distance<.18:
                                candidate["failure"]="entry IK"
                                continue
                            pre=grasp_goal-axis*entry_distance
                            try:
                                prep=solve(pre+[0,0,.07],seed,orientation,local_only=True)
                            except AssertionError:
                                candidate["failure"]="preparation IK"
                                continue
                            candidate.pop("failure",None)
                            r["approach_axis_world"]=axis.tolist()
                            r["grasp_target_m"]=point.tolist()
                            r["pregrasp_target_m"]=pre.tolist()
                            r["ray_endpoint_distance_from_center_m"]=end_distance
                            r["approach_length_m"]=entry_distance-end_distance
                            r["approach_yaw_deg"]=float(np.rad2deg(yaw))+yaw_deg
                            r["approach_pitch_deg"]=pitch_deg
                            return (prep,seed,list(reversed(reverse_path[:-1]))),axis,orientation,np.zeros(3)
                    raise RuntimeError("상부 및 측면 접근의 파지 경로 IK를 찾지 못했습니다.")

                force_control=None
                async def tick(n):
                    for _ in range(n):
                        await app.next_update_async()
                        assert timeline.is_playing(),"simulation paused externally"
                        if force_control is not None:
                            force_control()
                def current_bag_center(pose):
                    return pose[:3,:3] @ local_center + pose[:3,3]

                def bag_pose_changed():
                    pose=rigid_pose(obj)
                    shift=np.linalg.norm(current_bag_center(pose)-grasp_center)
                    turn=Rotation.from_matrix(bag_rotation_initial.T @ pose[:3,:3]).magnitude()
                    return shift>=PREP_REPLAN_DISTANCE_M or turn>=PREP_REPLAN_ANGLE_RAD

                async def go(goal):
                    start=robot.get_dof_positions()[0,arm].copy()
                    for frame in range(300):
                        if bag_pose_changed():
                            # 이전 목표는 거두고 현재 자세에서 새 경로를 계산합니다.
                            targets[0,arm]=robot.get_dof_positions()[0,arm]
                            cmd()
                            return False
                        if frame<120:
                            f=frame/119
                            targets[0,arm]=start+(goal-start)*f*f*(3-2*f)
                            cmd()
                        else:
                            residual=np.max(np.abs(robot.get_dof_positions()[0,arm]-goal))
                            if residual<.025:
                                return True
                        await tick(1)
                    r["tracking_target_q"]=goal.tolist()
                    r["tracking_actual_q"]=robot.get_dof_positions()[0,arm].tolist()
                    raise RuntimeError(f"arm tracking error: {residual:.3f} rad")

                async def grip(a):
                    targets[0,fingers]=[a,-a]; cmd()
                    await tick(45)
                sensors=[]
                if not ready_only:
                    r["step"]="contact sensor initialization"
                    # 패드별 봉투 접촉력만 읽습니다. 바닥과 로봇의 접촉은 제어에서 제외합니다.
                    for name in ("FingerNegative","FingerPositive"):
                        slide=UsdPhysics.PrismaticJoint.Get(stage,f"{tool}/{name}Slide")
                        body=slide.GetBody1Rel().GetTargets()[0]
                        sensor=sim.create_rigid_contact_view(str(body),[bag_path])
                        if sensor is None or sensor.sensor_count!=1 or sensor.filter_count!=1:
                            raise RuntimeError(f"접촉력 센서를 초기화하지 못했습니다: {body}")
                        sensors.append(sensor)
                    if not resume_grasp:
                        await grip(0)
                if resume_grasp:
                    r["approach_mode"]="resume_held_grasp"
                else:
                    r["ready_only"]=ready_only
                scene=next(p for p in stage.Traverse() if p.IsA(UsdPhysics.Scene))
                hz=PhysxSchema.PhysxSceneAPI(scene).GetTimeStepsPerSecondAttr().Get()
                physics_dt=1.0/float(hz or 60)
                if not resume_grasp:
                    r["preparation_replans"]=[]
                    for attempt in range(MAX_PREP_REPLANS+1):
                        root_pose=rigid_pose(obj)
                        grasp_center=current_bag_center(root_pose)
                        bag_rotation_initial=root_pose[:3,:3]
                        r["grasp_center_m"]=grasp_center.tolist()
                        r["world_bbox_extent_m"]=(np.abs(bag_rotation_initial)@size).tolist()
                        base=rigid_pose(base_view)
                        q=robot.get_dof_positions()[0,arm].astype(float)
                        r["step"]="plan ready reach"
                        half_height=r["world_bbox_extent_m"][2]*.5
                        ready_goal=None if from_current_pose else plan_ready_reach(grasp_center,q,half_height)
                        ready_complete=True
                        if ready_goal is not None:
                            r["step"]="reach toward bag"
                            ready_complete=await go(ready_goal)
                        if ready_only and ready_complete:
                            r["step"]="ready pose held" if ready_goal is not None else "ready pose unavailable"
                            return
                        if direct_grasp and ready_complete:
                            # 현재 그리퍼 자세에서 봉투 몸통을 향하는 직선만 풉니다.
                            pose=rigid_pose(actual_tool)
                            orientation=pose[:3,:3]
                            tcp=pose[:3,3]+orientation@grasp_offset
                            ray=grasp_center-tcp
                            distance=np.linalg.norm(ray)
                            axis=ray/distance if distance>1e-6 else orientation[:,0]
                            capture_offset=np.zeros(3)
                            seed=robot.get_dof_positions()[0,arm].astype(float)
                            insertion_path=[]
                            r["approach_mode"]="direct_from_ready"
                            r["direct_start_tcp_m"]=tcp.tolist()
                            r["direct_target_m"]=grasp_center.tolist()
                            r["direct_requested_m"]=float(distance)
                            # 가까운 점부터 순서대로 풀어 연결되는 구간까지만 실행합니다.
                            for travel in np.linspace(0.,distance,int(np.ceil(distance/.015))+1)[1:]:
                                base=rigid_pose(base_view)
                                try:
                                    seed=solve(tcp+axis*travel,seed,orientation,local_only=True)
                                except AssertionError as exc:
                                    r["direct_ik_stop"]={"distance_m":float(travel),"reason":str(exc)}
                                    break
                                insertion_path.append(seed)
                            if not insertion_path and distance>.015:
                                raise RuntimeError("현재 그리퍼 각도에서 직선 접근의 첫 점에 도달할 수 없습니다.")
                            break
                        if ready_complete:
                            r["step"]="plan preparation"
                            q=robot.get_dof_positions()[0,arm].astype(float)
                            plan,axis,orientation,capture_offset=plan_approach(grasp_center,q)
                            prep,entry_goal,insertion_path=plan
                            r["step"]="pre-approach"
                            if await go(prep):
                                r["step"]="side alignment"
                                if await go(entry_goal):
                                    break
                        r["preparation_replans"].append({
                            "from_center_m":grasp_center.tolist(),
                            "to_center_m":current_bag_center(rigid_pose(obj)).tolist(),
                        })
                        if attempt==MAX_PREP_REPLANS:
                            raise RuntimeError("봉투가 반복해서 움직여 준비 자세를 확정하지 못했습니다.")
                        # 밀린 직후의 순간 위치보다 안정된 위치에서 다음 IK를 풉니다.
                        await tick(12)
                    r["step"]="direct insertion" if direct_grasp else "horizontal insertion"
                    # 전진 목표를 한 경로로 연결하고 마지막 4cm에서 감속합니다.
                    from scipy.interpolate import PchipInterpolator
                    entry=robot.get_dof_positions()[0,arm].copy()
                    approach=(PchipInterpolator(np.linspace(0,1,len(insertion_path)+1),
                                                np.vstack([entry,*insertion_path]),axis=0)
                              if insertion_path else lambda fraction: entry)
                    progress=np.r_[np.linspace(0,.84,100,endpoint=False),
                                   1.-.16*(1.-np.linspace(0,1,45))**2]
                    # 열린 핑거 사이에서 본 봉투 중심으로 실제 진입 깊이와 좌우 정렬을 판단합니다.
                    neg_bounds,pos_bounds=finger_bounds
                    throat_center_y=(neg_bounds[1][1]+pos_bounds[0][1])*.5
                    throat_half_width=(pos_bounds[0][1]-neg_bounds[1][1])*.5
                    lateral_tolerance=max(0.,throat_half_width-min(size[:2])*.5)
                    tip_x=min(neg_bounds[1][0],pos_bounds[1][0])
                    pad_half_height=min((hi[2]-lo[2])*.5 for lo,hi in finger_bounds)
                    deep_x=max(max(lo[0] for lo,_ in finger_bounds)+INSERTION_STEP_M,
                               grasp_offset[0]-EXTRA_INSERTION_M)
                    one_side_frames=0
                    housing_contact_frames=0
                    approach_chassis_position=position(chassis_view)
                    housing_filter=sim.create_rigid_contact_view(
                        tool+"/Housing",[bag_path,"/World/tray_amr/trash_basket"]
                    )
                    blocking_tray_contact=None

                    def observe_insertion():
                        nonlocal one_side_frames, housing_contact_frames
                        if housing_filter is not None and housing_filter.sensor_count==1:
                            force=float(np.max(np.linalg.norm(housing_filter.get_contact_force_matrix(physics_dt)[0],axis=1)))
                            housing_contact_frames=housing_contact_frames+1 if force>=HOUSING_FORCE_LIMIT_N else 0
                            r["peak_housing_contact_force_n"]=max(force,r.get("peak_housing_contact_force_n",0.))
                        chassis_shift=float(np.linalg.norm((position(chassis_view)-approach_chassis_position)[:2]))
                        r["approach_chassis_shift_m"]=chassis_shift
                        if (blocking_tray_contact is not None or housing_contact_frames>=HOUSING_FORCE_FRAMES
                                or chassis_shift>MAX_CHASSIS_SHIFT_M):
                            targets[0,arm]=robot.get_dof_positions()[0,arm]
                            cmd()
                            r["blocking_tray_contact"]=blocking_tray_contact
                            raise RuntimeError("트레이 간섭, 본체 접촉력 또는 차체 밀림 한계를 넘어 접근을 멈췄습니다.")
                        bag_pose=rigid_pose(obj)
                        center=current_bag_center(bag_pose)
                        tool_pose=rigid_pose(actual_tool)
                        local=tool_pose[:3,:3].T@(center+capture_offset-tool_pose[:3,3])
                        shift=center-grasp_center
                        along=float(np.dot(shift,axis))
                        sideways=float(np.linalg.norm(shift-along*axis))
                        tilt=float(np.dot(bag_pose[:3,2],bag_rotation_initial[:,2]))
                        forces=np.array([np.linalg.norm(sensor.get_contact_force_matrix(physics_dt)[0,0])
                                         for sensor in sensors])
                        one_side_frames=one_side_frames+1 if (
                            np.max(forces)>=SIDE_CONTACT_N and np.min(forces)<5.
                        ) else 0
                        aligned=(abs(local[1]-throat_center_y)<=lateral_tolerance
                                 and abs(local[2]-grasp_offset[2])<=pad_half_height)
                        inside=aligned and deep_x<=local[0]<=tip_x-INSERTION_STEP_M
                        r["bag_center_in_housing_m"]=local.tolist()
                        r["insertion_pad_force_n"]=forces.tolist()
                        r["bag_forward_shift_m"]=along
                        if (along>MAX_BAG_PUSH_M or sideways>.025
                                or tilt<np.cos(np.deg2rad(15)) or one_side_frames>=4):
                            targets[0,arm]=robot.get_dof_positions()[0,arm]
                            cmd()
                            raise RuntimeError("봉투가 밀리거나 한쪽 핑거에 걸려 추가 전진을 중단했습니다.")
                        return local,inside,bool(np.all(forces>=5.))

                    for fraction in progress:
                        _,inside,both_touch=observe_insertion()
                        if inside and both_touch:
                            targets[0,arm]=robot.get_dof_positions()[0,arm]
                            cmd()
                            break
                        targets[0,arm]=approach(fraction)
                        cmd()
                        await tick(1)
                    for _ in range(60):
                        local,inside,both_touch=observe_insertion()
                        tracking=np.max(np.abs(robot.get_dof_positions()[0,arm]-targets[0,arm]))
                        if tracking<.025 or (inside and both_touch):
                            break
                        await tick(1)
                    local,inside,both_touch=observe_insertion()
                    r["extra_insertion_m"]=0.0
                    if inside and not both_touch:
                        # 목표를 열어 둔 채 5 mm씩 전진합니다. 실제로 들어오는지 매 단계 확인합니다.
                        r["step"]="guided insertion"
                        pose=rigid_pose(actual_tool)
                        tcp=pose[:3,3]+pose[:3,:3]@grasp_offset
                        last_seed=robot.get_dof_positions()[0,arm].astype(float)
                        for depth in np.arange(INSERTION_STEP_M,EXTRA_INSERTION_M+1e-9,INSERTION_STEP_M):
                            if local[0]-deep_x<INSERTION_STEP_M:
                                break
                            try:
                                next_seed=solve(tcp+axis*depth,last_seed,orientation,local_only=True)
                            except AssertionError:
                                break
                            previous_x=local[0]
                            targets[0,arm]=next_seed
                            cmd()
                            r["extra_insertion_m"]=float(depth)
                            for _ in range(INSERTION_SETTLE_FRAMES):
                                await tick(1)
                                local,inside,both_touch=observe_insertion()
                                if both_touch:
                                    break
                            last_seed=next_seed
                            if both_touch or not inside or previous_x-local[0]<INSERTION_STEP_M*.2:
                                break
                    # 진입을 끝낸 실제 팔 자세에서 그리퍼만 닫습니다.
                    targets[0,arm]=robot.get_dof_positions()[0,arm]
                    cmd()
                    if not inside or tip_x-local[0]<MIN_CAPTURE_DEPTH_M:
                        raise RuntimeError("봉투 몸통이 양쪽 핑거 사이에 충분히 들어오지 않았습니다.")
                r["step"]="close"
                width=min(size[0],size[1])
                force_attr=stage.GetPrimAtPath(root).GetAttribute("echo:targetPadForceN")
                target_force_n=float(force_attr.Get()) if force_attr and force_attr.HasAuthoredValueOpinion() else 85.0
                if not 65.0 <= target_force_n <= 85.0:
                    raise ValueError("핑거당 목표 접촉력은 65~85 N 사이로 설정하세요.")
                contact_min_n=max(50.0,target_force_n-10.0)
                contact_max_n=target_force_n+10.0
                limits=robot.get_dof_limits()[0,fingers]
                signs=np.array([1.,-1.])
                lower=np.array([limits[0,0],-limits[1,1]])
                upper=np.minimum([limits[0,1],-limits[1,0]],.085)
                command=np.clip(targets[0,fingers]*signs,lower,upper)
                filtered=np.zeros(2)
                stable_frames=0
                r["bag_width_m"]=float(width)
                r["target_force_per_pad_n"]=target_force_n

                def update_contact_force():
                    nonlocal stable_frames
                    measured=np.array([
                        np.linalg.norm(sensor.get_contact_force_matrix(physics_dt)[0,0])
                        for sensor in sensors
                    ])
                    if not np.all(np.isfinite(measured)):
                        raise RuntimeError("봉투 접촉력 측정값이 유효하지 않습니다.")
                    filtered[:]=.8*filtered+.2*measured
                    # 약한 쪽을 더 닫고 강한 쪽을 풀어 두 패드의 힘을 따로 맞춥니다.
                    correction=np.clip((target_force_n-filtered)*.00001,-.00035,.00035)
                    command[:]=np.clip(command+correction,lower,upper)
                    targets[0,fingers]=command*signs
                    cmd()
                    stable_frames=stable_frames+1 if np.all(
                        (filtered>=contact_min_n)&(filtered<=contact_max_n)
                    ) else 0
                    r["pad_normal_force_n"]=filtered.tolist()
                    r["peak_pad_normal_force_n"]=np.maximum(
                        r.get("peak_pad_normal_force_n",[0.,0.]),measured
                    ).tolist()

                force_control=update_contact_force
                for _ in range(420):
                    await tick(1)
                    if stable_frames>=15:
                        break
                else:
                    raise RuntimeError("양쪽 패드의 접촉력이 목표 범위에서 안정되지 않았습니다.")
                r["finger_m"]=robot.get_dof_positions()[0,fingers].tolist()
                if direct_grasp and not place_on_tray:
                    r["step"]="grasp held"
                    r["grasp_success"]=True
                    return
                if place_on_tray:
                    tray_path="/World/tray_amr/trash_basket"
                    tray_prim=stage.GetPrimAtPath(tray_path)
                    tray_body=sim.create_rigid_body_view(tray_path)
                    tray_cache=UsdGeom.BBoxCache(Usd.TimeCode.Default(),["default","render"])
                    authored_tray=UsdGeom.Xformable(tray_prim).ComputeLocalToWorldTransform(0).RemoveScaleShear()
                    inverse_tray=authored_tray.GetInverse()
                    walls=[
                        tray_cache.ComputeWorldBound(tray_prim.GetChild("geometry").GetChild(name)).ComputeAlignedRange()
                        for name in ("wall_front","wall_back","wall_left","wall_right")
                    ]
                    if any(wall.IsEmpty() for wall in walls):
                        raise RuntimeError("트레이 벽 경계를 읽지 못했습니다.")
                    wall_centers=np.array([inverse_tray.Transform(wall.GetMidpoint()) for wall in walls])
                    center_xy=wall_centers.mean(axis=0)[:2]
                    rim_z=max(float(inverse_tray.Transform(wall.GetMax())[2]) for wall in walls)
                    tray_pose=rigid_pose(tray_body)
                    release_xy=(tray_pose@np.r_[center_xy,rim_z,1.])[:2]
                    world_rim=(tray_pose@np.array([*center_xy,rim_z,1.]))[2]

                    bag_pose=rigid_pose(obj)
                    held_center=current_bag_center(bag_pose)
                    housing=rigid_pose(actual_tool)
                    held_tcp=housing[:3,3]+housing[:3,:3]@grasp_offset
                    bag_to_tcp=held_tcp-held_center
                    # 고정한 그리퍼 자세에서 봉투의 실제 몸통 하단이 트레이 테두리를 지나도록 합니다.
                    local_extent=np.asarray(body_bounds.GetSize())*.5
                    half_height=max(float(local_extent[2]),.10)
                    rise=max(.10,world_rim+half_height+TRAY_DROP_CLEARANCE_M-held_center[2])
                    r["grasp_success"]=True
                    r["step"]="plan lift and tray release"
                    r["transfer_ik_failures"]=[]
                    initial_q=robot.get_dof_positions()[0,arm].astype(float)
                    base=rigid_pose(base_view)
                    initial_orientation=housing[:3,:3]
                    tcp_offset_local=initial_orientation.T@bag_to_tcp
                    plan=None
                    for extra_height,pitch_deg in ((0.,0),(.12,0),(.24,0),(.12,-25),
                                                   (.12,25),(.24,-25),(.24,25)):
                        above=held_tcp+np.array([0.,0.,rise+extra_height])
                        release_orientation=initial_orientation@Rotation.from_euler(
                            "y",pitch_deg,degrees=True).as_matrix()
                        rotated_offset=release_orientation@tcp_offset_local
                        release_tcp=np.r_[release_xy+rotated_offset[:2],above[2]]
                        legs=(
                            ("lift clear of tray",held_tcp,above,0.,0.),
                            ("move above tray",above,release_tcp,0.,float(pitch_deg)),
                        )
                        route=[]
                        seed=initial_q
                        try:
                            for phase,start,end,start_pitch,end_pitch in legs:
                                step_count=max(1,int(np.ceil(np.linalg.norm(end-start)/.01)),
                                               int(np.ceil(abs(end_pitch-start_pitch)/3.)))
                                for fraction in np.linspace(0.,1.,step_count+1)[1:]:
                                    rotation=initial_orientation@Rotation.from_euler(
                                        "y",start_pitch+(end_pitch-start_pitch)*fraction,
                                        degrees=True).as_matrix()
                                    seed=solve(start+(end-start)*fraction,seed,rotation,local_only=True)
                                    route.append((phase,seed))
                        except AssertionError as exc:
                            r["transfer_ik_failures"].append({
                                "extra_height_m":extra_height,"pitch_deg":pitch_deg,"reason":str(exc),
                            })
                            continue
                        plan=route,seed,above,release_tcp
                        break
                    if plan is None:
                        raise RuntimeError("봉투를 든 자세에서 트레이 위까지 이어지는 IK 경로를 찾지 못했습니다.")
                    route,seed,above,release_tcp=plan
                    r["lift_goal_m"]=above.tolist()
                    r["release_goal_m"]=release_tcp.tolist()
                    r["transfer_pitch_deg"]=pitch_deg

                    blocking_tray_contact=None
                    initial_tray_position=position(tray_body)
                    initial_car_position=position(chassis_view)
                    for phase,joint_goal in route:
                        r["step"]=phase
                        targets[0,arm]=joint_goal
                        cmd()
                        await tick(8)
                        current_center=current_bag_center(rigid_pose(obj))
                        r["lift_m"]=float(current_center[2]-held_center[2])
                        tray_shift=np.linalg.norm((position(tray_body)-initial_tray_position)[:2])
                        car_shift=np.linalg.norm((position(chassis_view)-initial_car_position)[:2])
                        if blocking_tray_contact or max(tray_shift,car_shift)>MAX_CHASSIS_SHIFT_M:
                            targets[0,arm]=robot.get_dof_positions()[0,arm]
                            cmd()
                            raise RuntimeError("트레이 간섭 또는 차체 밀림으로 운반을 멈췄습니다.")
                        live_tool=rigid_pose(actual_tool)
                        expected_center=(live_tool@np.r_[grasp_offset-tcp_offset_local,1.])[:3]
                        if np.linalg.norm(current_center-expected_center)>.06:
                            targets[0,arm]=robot.get_dof_positions()[0,arm]
                            cmd()
                            raise RuntimeError("들어 올리는 중 봉투가 미끄러졌습니다.")
                    for _ in range(60):
                        if np.max(np.abs(robot.get_dof_positions()[0,arm]-seed))<.025:
                            break
                        await tick(1)
                    release_center=current_bag_center(rigid_pose(obj))
                    if (np.linalg.norm(release_center[:2]-release_xy)>.05
                            or release_center[2]-half_height<world_rim-.012):
                        raise RuntimeError("봉투가 트레이 위의 놓기 위치에 도달하지 않았습니다.")
                    r["step"]="release above tray"
                    force_control=None
                    await grip(0)
                    await tick(90)
                    final_center=current_bag_center(rigid_pose(obj))
                    final_tray=rigid_pose(tray_body)
                    in_tray=(np.linalg.inv(final_tray)@np.r_[final_center,1.])[:3]
                    r["final_bag_center_m"]=final_center.tolist()
                    r["final_bag_in_tray_m"]=in_tray.tolist()
                    limits=np.max(np.abs(wall_centers[:,:2]-center_xy),axis=0)
                    r["placement_success"]=bool(np.all(np.abs(in_tray[:2]-center_xy)<limits)
                                                and 0.<in_tray[2]<rim_z
                                                and np.linalg.norm(obj.get_velocities()[0,:3])<.05)
                    r["step"]="tray placement complete" if r["placement_success"] else "release unverified"
                    return

                pose=rigid_pose(actual_tool)
                lift_start=pose[:3,3]+pose[:3,:3]@grasp_offset
                lift_seed=robot.get_dof_positions()[0,arm].astype(float)
                lift_orientation=pose[:3,:3]
                lift_retract_axis=axis.copy()
                lift_retract_axis[2]=0.
                r["step"]="plan lift"
                # 바닥에서 5 cm를 뗀 뒤 기울기와 몸쪽 이동을 함께 탐색합니다.
                def scan_lift(retract_m,pitch_deg):
                    seed=lift_seed
                    waypoints=[]
                    for delta in np.arange(.01,1.21,.01):
                        blend=float(np.clip((delta-.05)/.25,0.,1.))
                        rotation=lift_orientation@Rotation.from_euler("y",pitch_deg*blend,degrees=True).as_matrix()
                        point=lift_start+np.array([0.,0.,delta])-lift_retract_axis*retract_m*blend
                        try:
                            next_q=solve(point,seed,rotation,local_only=True)
                        except AssertionError:
                            break
                        if np.max(np.abs(next_q-seed))>.22:
                            break
                        waypoints.append((float(delta),next_q))
                        seed=next_q
                    return waypoints

                candidates=[
                    (scan_lift(retract,pitch),retract,pitch)
                    for retract in (0.,.05,.10)
                    for pitch in (0.,-20.,20.,-40.,40.)
                ]
                lift_path,retract,pitch=max(candidates,key=lambda candidate:len(candidate[0]))
                if not lift_path:
                    raise RuntimeError("실제 파지 위치에서 연속 상승 IK 경로를 찾지 못했습니다.")
                r["lift_candidate_count"]=len(candidates)
                r["lift_retract_m"]=retract
                r["lift_pitch_deg"]=pitch
                r["planned"]=bool(lift_path)
                if lift_path:
                    r["planned_grasp_height_m"]=float(lift_start[2]+lift_path[-1][0])
                r["before_lift"]=position(obj).tolist()
                r["requested_rise_m"]=lift_path[-1][0]
                out.write_text(json.dumps(data,indent=2))
                waypoints=np.vstack([robot.get_dof_positions()[0,arm],*[q for _,q in lift_path]])
                from scipy.interpolate import PchipInterpolator
                path=PchipInterpolator(np.linspace(0,1,len(waypoints)),waypoints,axis=0)
                for f in np.linspace(0,1,180):
                    targets[0,arm]=path(f*f*(3-2*f))
                    cmd()
                    await tick(1)
                    r["lift_m"]=float(position(obj)[2]-initial[2])
                    r["peak_lift_m"]=max(r.get("peak_lift_m",0),r["lift_m"])
                r["commanded_rise_m"]=lift_path[-1][0]
                r["end_joint_error_rad"]=float(np.max(np.abs(robot.get_dof_positions()[0,arm]-waypoints[-1])))
                r["phase"]="hold_10s"
                lifted=position(obj).copy()
                await tick(600)
                after_hold=position(obj)
                r["final_lift_m"]=float(after_hold[2]-initial[2])
                r["hold_drift_m"]=float(lifted[2]-after_hold[2])
                r["success"]=bool(r.get("lift_m",0)>=max(.05,r["commanded_rise_m"]-.075) and abs(r["hold_drift_m"])<.03)
            except Exception:
                r["error"]=traceback.format_exc().strip().splitlines()[-1]
            out.write_text(json.dumps(data,indent=2))
    except Exception:
        data["error"]=traceback.format_exc()
    finally:
        data["contacts"]=locals().get("contacts",[])
        data["tray_contact_events"]=locals().get("tray_contacts",[])
        data["done"]=True
        out.write_text(json.dumps(data,indent=2))


def prepare_contact_reports(stage):
    tool="/World/arm_amr/m0609_2fgp20/Tool_2FGP20"
    housing=stage.GetPrimAtPath(tool+"/Housing")
    PhysxSchema.PhysxContactReportAPI.Apply(housing).CreateThresholdAttr(0.0)
    for name in ("FingerNegative","FingerPositive"):
        joint=UsdPhysics.PrismaticJoint.Get(stage,f"{tool}/{name}Slide")
        body=stage.GetPrimAtPath(joint.GetBody1Rel().GetTargets()[0])
        if not body.HasAPI(UsdPhysics.RigidBodyAPI):
            raise RuntimeError(f"핑거 강체를 찾을 수 없습니다: {body.GetPath()}")
        PhysxSchema.PhysxContactReportAPI.Apply(body).CreateThresholdAttr(0.0)



async def north():
    timeline.play()
    try:
        for _ in range(30): await app.next_update_async()
        sim=omni.physics.tensors.create_simulation_view("numpy")
        await asyncio.gather(*(run(name,sim) for name in NORTH_NAMES))
    finally:
        timeline.pause()

NORTH_NAMES=("M0609",)
