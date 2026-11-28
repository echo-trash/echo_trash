import asyncio,json,traceback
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
def bag_size(bag):
    """시험 봉투의 USD 형상에서 현재 외형 치수를 읽습니다."""
    model=bag.GetChild("TiedBagModel")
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
async def run(label,sim):
    data={}
    out=Path(gettempdir()) / f"echo_north_follow_{label}.json"
    try:
        bag_path=f"/World/SelectionTestBags/{label}/N"
        contacts=[]
        def record(headers, points):
            for h in headers:
                actors=[str(PhysicsSchemaTools.intToSdfPath(i)) for i in (h.actor0,h.actor1)]
                if bag_path in actors or f"/World/ArmComparison/{label}/Model/" in ' '.join(actors):
                    shapes=[str(PhysicsSchemaTools.intToSdfPath(i)) for i in (h.collider0,h.collider1)]
                    if shapes not in contacts and len(contacts)<30: contacts.append(shapes)
        subscription=omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(record)
        for direction in (1,):
            r=data[label]={}
            try:
                root=f"/World/ArmComparison/{label}"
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
                art=next(p for p in Usd.PrimRange(stage.GetPrimAtPath(root+"/ArmAMR")) if p.HasAPI(UsdPhysics.ArticulationRootAPI))
                robot=sim.create_articulation_view(str(art.GetPath()))
                assert robot.count==1
                names=list(robot.shared_metatype.dof_names)
                arm=[names.index(j.GetPrim().GetName()) for j in joints]
                fingers=[names.index(n+"Slide") for n in ("FingerNegative","FingerPositive")]
                idx=np.array([0],np.int32)
                targets=robot.get_dof_positions().copy()
                def cmd():
                    robot.set_dof_position_targets(targets,idx)
                base=rigid_pose(sim.create_rigid_body_view(str(joints[0].GetBody0Rel().GetTargets()[0])))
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
                # 봉투의 로컬 형상 중심을 현재 월드 좌표로 변환합니다.
                size=bag_size(stage.GetPrimAtPath(bag_path))
                model_prim=stage.GetPrimAtPath(bag_path).GetChild("TiedBagModel")
                bounds=UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "proxy"]).ComputeRelativeBound(model_prim, stage.GetPrimAtPath(bag_path)).ComputeAlignedRange()
                local_center=(np.array(bounds.GetMin(),dtype=float)+np.array(bounds.GetMax(),dtype=float))*.5
                root_pose=rigid_pose(obj)
                grasp_center=(root_pose@np.r_[local_center,1.0])[:3]
                world_extent=np.abs(root_pose[:3,:3])@np.array(size,dtype=float)
                center_offset=grasp_center-initial
                r["grasp_center_m"]=grasp_center.tolist()
                r["world_bbox_extent_m"]=world_extent.tolist()
                q=targets[0,arm].astype(float)
                r["tool_fk_error_m"]=float(np.linalg.norm(fk(q)[:3,3]-rigid_pose(actual_tool)[:3,3]))
                assert r["tool_fk_error_m"]<.035,"joint kinematics do not match"
                # 로봇 전방(+X)에서 수평으로 접근합니다.
                orientation=Rotation.from_euler("z",90,degrees=True).as_matrix()
                # 손가락 사이 중심을 실물 패드가 있는 높이로 맞춘다.
                def solve(point, seed, tool_rotation=orientation, local_only=False):
                    goal=np.array(point)-tool_rotation[:,0]*.295
                    def err(a):
                        m=fk(a)
                        return np.r_[m[:3,3]-goal,.4*Rotation.from_matrix(tool_rotation.T@m[:3,:3]).as_rotvec()]
                    guesses=[seed,np.zeros(6),[0,-1.4,1.6,-1.7,1.5,0],[2.9,-1.2,1.6,-1.7,1.5,0],[-2,-.7,-1.4,1,1.5,0]]
                    sols=[least_squares(err,g,max_nfev=65) for g in (guesses[:1] if local_only else guesses)]
                    raw=[seed+((s.x-seed+np.pi)%(2*np.pi)-np.pi) for s in sols if np.linalg.norm(err(s.x))<.007]
                    limits=robot.get_dof_limits()[0,arm]
                    sol=[v for v in raw if np.all(v>=limits[:,0]) and np.all(v<=limits[:,1])]
                    assert sol, f"IK unavailable for {point}"
                    return min(sol,key=lambda v:np.linalg.norm(v-seed))
                x,y,z=map(float,grasp_center)
                center=np.array([x,y,z])
                center=grasp_center.copy()
                seed=int(np.random.SeedSequence().entropy)
                rng=np.random.default_rng(seed)
                r["random_seed"]=seed
                jitter_attr=stage.GetPrimAtPath(root).GetAttribute("echo:graspDepthJitterM")
                jitter_m=float(jitter_attr.Get() or 0.) if jitter_attr else 0.
                if not 0. <= jitter_m <= .005:
                    raise ValueError("접근 깊이 편차는 0~5 mm로 설정하세요.")
                noise_m=float(rng.uniform(-jitter_m,jitter_m)) if jitter_m else 0.
                depth_m=.015+noise_m
                # 하단 파지 높이를 1 cm 단위로 바꾸되 한 실행에서는 고정합니다.
                height_noise_m=float(rng.choice([-.01,0.,.01]))
                r["grasp_height_jitter_sample_m"]=height_noise_m
                r["grasp_depth_extra_m"]=depth_m
                r["grasp_depth_jitter_sample_m"]=noise_m
                # 차체 옆 준비 자세와 수평 접근 방향을 함께 탐색합니다.
                initial_q=q.copy()
                bag_rotation_initial=root_pose[:3,:3]
                open_tool=rigid_pose(actual_tool)
                geom=UsdGeom.BBoxCache(Usd.TimeCode.Default(),["default","render"]).ComputeWorldBound(stage.GetPrimAtPath(tool)).ComputeAlignedRange()
                tip_reach=max(float(np.dot(np.array(corner)-open_tool[:3,3],open_tool[:3,0])) for corner in __import__("itertools").product(*zip(geom.GetMin(),geom.GetMax())))
                picked=None
                # 바닥 위 구면 띠에서 면적 기준으로 방향을 뽑고 파지점을 향합니다.
                r["approach_candidates"]=[]
                for attempt in range(48):
                    # 큰 각도와 정면 부근의 낮은 각도를 번갈아 탐색합니다.
                    yaw=float(rng.uniform(-180.,180.) if attempt % 2 == 0 else rng.uniform(55.,125.))
                    max_pitch_deg=35. if attempt % 2 == 0 else 10.
                    pitch=float(np.rad2deg(np.arcsin(rng.uniform(0.,np.sin(np.deg2rad(max_pitch_deg))))))
                    height_offset=(-.07,-.035,.005)[attempt % 3]+height_noise_m
                    orientation=Rotation.from_euler("ZY",[yaw,pitch],degrees=True).as_matrix()
                    axis=orientation[:,0]
                    extent_along_axis=float(np.dot(np.abs(root_pose[:3,:3].T@axis),np.array(size))*.5)
                    approach_m=float(np.clip(extent_along_axis+tip_reach-.295+depth_m+.05,.06,.30))
                    grasp_goal=center+np.array([0.,0.,height_offset])+depth_m*axis
                    pre=grasp_goal-approach_m*axis
                    r["approach_candidates"].append([yaw,pitch])
                    try:
                        prep=solve(pre+[0,0,.07],initial_q,orientation)
                        entry=solve(pre,prep,orientation)
                        ik_seed=entry
                        approach_steps=[]
                        for distance in np.linspace(approach_m,0,11)[1:]:
                            ik_seed=solve(grasp_goal-distance*axis,ik_seed,orientation,local_only=True)
                            approach_steps.append(ik_seed)
                    except AssertionError:
                        continue
                    picked=(prep,entry,approach_steps,yaw,approach_m)
                    r["approach_pitch_deg"]=pitch
                    r["approach_start_m"]=pre.tolist()
                    break
                assert picked,"48개 무작위 방향에서 연속 접근 경로를 찾지 못했습니다."
                plan=list(picked[:2])
                insertion=picked[2]
                r["grasp_target_height_m"]=float(grasp_goal[2])
                r["ready_yaw_deg"]=picked[3]
                r["approach_length_m"]=picked[4]
                # 바닥에서 5 cm를 뗀 뒤 기울기와 몸쪽 이동을 함께 탐색합니다.
                def scan_lift(retract_m,pitch_deg):
                    seed=insertion[-1]
                    waypoints=[]
                    for delta in np.arange(.01,1.21,.01):
                        blend=float(np.clip((delta-.05)/.25,0.,1.))
                        rotation=orientation@Rotation.from_euler("y",pitch_deg*blend,degrees=True).as_matrix()
                        point=grasp_goal+np.array([0.,0.,delta])-axis*retract_m*blend
                        try:
                            next_q=solve(point,seed,rotation,local_only=True)
                        except AssertionError:
                            break
                        if np.max(np.abs(next_q-seed))>.22:
                            break
                        waypoints.append((float(delta),next_q))
                        seed=next_q
                    return waypoints

                # 관절 한계 내에서 연속으로 도달한 최고 파지점 높이를 선택합니다.
                candidates=[
                    (scan_lift(retract,pitch),retract,pitch)
                    for retract in (0.,.05,.10)
                    for pitch in (0.,-20.,20.,-40.,40.)
                ]
                lift_path,retract,pitch=max(candidates,key=lambda candidate:len(candidate[0]))
                assert lift_path,"no feasible upward path"
                r["lift_candidate_count"]=len(candidates)
                r["lift_retract_m"]=retract
                r["lift_pitch_deg"]=pitch
                r["planned_grasp_height_m"]=float(grasp_goal[2]+lift_path[-1][0])
                r["planned"]=True
                force_control=None
                async def tick(n,protect=False):
                    for _ in range(n):
                        await app.next_update_async()
                        assert timeline.is_playing(),"simulation paused externally"
                        if force_control is not None:
                            force_control()
                        if protect:
                            assert np.linalg.norm(position(obj)-initial)<.025,f"target displaced during approach: {position(obj)-initial}, tool position {position(actual_tool)}"
                async def go(q,protect=False):
                    a=robot.get_dof_positions()[0,arm].copy()
                    for f in np.linspace(0,1,120):
                        targets[0,arm]=a+(q-a)*f*f*(3-2*f); cmd()
                        await tick(1,protect)
                    for _ in range(180):
                        await tick(1,protect)
                        residual=np.max(np.abs(robot.get_dof_positions()[0,arm]-q))
                        if residual<.025: break
                    else:
                        r['tracking_target_q']=q.tolist()
                        r['tracking_actual_q']=robot.get_dof_positions()[0,arm].tolist()
                        r['tracking_limits']=robot.get_dof_limits()[0,arm].tolist()
                        raise RuntimeError(f"arm tracking error: {residual:.3f} rad")
                async def grip(a):
                    targets[0,fingers]=[a,-a]; cmd()
                    await tick(45)
                r["step"]="contact sensor initialization"
                # 패드별 봉투 접촉력만 읽습니다. 바닥과 로봇의 접촉은 제어에서 제외합니다.
                finger_names=("FingerNegative","FingerPositive")
                sensors=[]
                for name in finger_names:
                    slide=UsdPhysics.PrismaticJoint.Get(stage,f"{tool}/{name}Slide")
                    body=slide.GetBody1Rel().GetTargets()[0]
                    sensor=sim.create_rigid_contact_view(str(body),[bag_path])
                    if sensor is None or sensor.sensor_count!=1 or sensor.filter_count!=1:
                        raise RuntimeError(f"접촉력 센서를 초기화하지 못했습니다: {body}")
                    sensors.append(sensor)
                await grip(0)
                r["step"]="approach"
                r["step"]="pre-approach"
                await go(plan[0],True)
                r["step"]="side alignment"
                await go(plan[1],True)
                r["step"]="horizontal insertion"
                scene=next(p for p in stage.Traverse() if p.IsA(UsdPhysics.Scene))
                hz=PhysxSchema.PhysxSceneAPI(scene).GetTimeStepsPerSecondAttr().Get()
                physics_dt=1.0/float(hz or 60)
                # 전진 목표를 한 경로로 연결하고 마지막 4cm에서 감속합니다.
                from scipy.interpolate import PchipInterpolator
                entry=robot.get_dof_positions()[0,arm].copy()
                approach=PchipInterpolator(np.linspace(0,1,len(insertion)+1),
                                            np.vstack([entry,*insertion]),axis=0)
                progress=np.r_[np.linspace(0,.84,100,endpoint=False),
                               1.-.16*(1.-np.linspace(0,1,45))**2]
                # 마지막 접근에서 작은 전방 밀림만 따라가며 핑거를 천천히 닫습니다.
                limits=robot.get_dof_limits()[0,fingers]
                preload_cap=min(.05,limits[0,1],-limits[1,0])
                preload=0.
                max_follow=.03
                last_seed=entry.copy()
                for fraction in np.r_[progress,np.ones(36)]:
                    live_pose=rigid_pose(obj)
                    displacement=(live_pose@np.r_[local_center,1.])[:3]-grasp_center
                    along=float(np.dot(displacement,axis))
                    lateral=np.linalg.norm(displacement-along*axis)
                    upright=float(np.dot(live_pose[:3,2],bag_rotation_initial[:,2]))
                    if along>max_follow or lateral>.025 or upright<np.cos(np.deg2rad(15)):
                        raise RuntimeError("봉투가 따라잡기 범위를 벗어났거나 기울었습니다.")
                    pad_forces=np.array([np.linalg.norm(sensor.get_contact_force_matrix(physics_dt)[0,0])
                                         for sensor in sensors])
                    if fraction>=.84 and np.all(pad_forces>=5.):
                        targets[0,arm]=robot.get_dof_positions()[0,arm]
                        cmd()
                        break
                    follow=float(np.clip(along,0.,max_follow))
                    goal=approach(fraction)
                    if fraction>=.84:
                        if follow>.002:
                            point=grasp_goal+axis*(follow-picked[4]*(1.-fraction))
                            goal=solve(point,last_seed,orientation,local_only=True)
                        preload=min(preload_cap,preload+.0006)
                        targets[0,fingers]=[preload,-preload]
                    targets[0,arm]=goal
                    last_seed=goal
                    cmd()
                    await tick(1)
                    r["follow_distance_m"]=follow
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
        data["done"]=True
        out.write_text(json.dumps(data,indent=2))


def prepare_contact_reports(stage):
    tool="/World/ArmComparison/M0609/Tool_2FGP20"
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

NORTH_NAMES=("M0609","M0609_2","M0609_3")

