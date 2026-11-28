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
    out=Path(gettempdir()) / f"echo_m0609_force_{label}.json"
    try:
        bag_path=f"/World/CurvedGripper_TestBags/{label}"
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
                art=next(p for p in Usd.PrimRange(stage.GetPrimAtPath(model)) if p.HasAPI(UsdPhysics.ArticulationRootAPI))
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
                orientation=Rotation.from_euler("z",0,degrees=True).as_matrix()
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
                axis=orientation[:,0]
                # 재현 가능한 기본값을 쓰고, 요청할 때만 깊이에 편차를 줍니다.
                jitter_attr=stage.GetPrimAtPath(root).GetAttribute("echo:graspDepthJitterM")
                jitter_m=float(jitter_attr.Get() or 0.) if jitter_attr else 0.
                if not 0. <= jitter_m <= .005:
                    raise ValueError("접근 깊이 편차는 0~5 mm로 설정하세요.")
                noise_m=float(np.random.default_rng().uniform(-jitter_m,jitter_m)) if jitter_m else 0.
                depth_m=.015+noise_m
                # 몸통 중앙보다 7 cm 아래를 기준으로 파지 높이를 1 cm 단위로 바꿉니다.
                height_noise_m=float(np.random.default_rng().choice([-.01,0.,.01]))
                grasp_goal=center+depth_m*axis+np.array([0.,0.,-.07+height_noise_m])
                r["grasp_height_jitter_sample_m"]=height_noise_m
                r["grasp_target_height_m"]=float(grasp_goal[2])
                r["grasp_depth_extra_m"]=depth_m
                r["grasp_depth_jitter_sample_m"]=noise_m
                pre=grasp_goal-.25*axis
                plan=[]
                for point in (pre+[0,0,.22],pre):
                    q=solve(point,q)
                    plan.append(q)
                insertion=[]
                for dist in np.linspace(.25,0,11)[1:]:
                    q=solve(grasp_goal-dist*axis,q)
                    insertion.append(q)
                # 바닥에서 5 cm를 뗀 뒤 기울기와 몸쪽 이동을 함께 탐색합니다.
                def scan_lift(retract_m,pitch_deg):
                    seed=insertion[-1]
                    waypoints=[]
                    for delta in np.arange(.01,1.21,.01):
                        blend=float(np.clip((delta-.05)/.25,0.,1.))
                        rotation=Rotation.from_euler("y",pitch_deg*blend,degrees=True).as_matrix()@orientation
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
                    for retract in (0.,.10,.20,.30,.40)
                    for pitch in (-60.,-30.,0.,30.,60.,90.)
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
                for fraction in progress:
                    targets[0,arm]=approach(fraction)
                    cmd()
                    await tick(1,True)
                    pad_contact=max(np.linalg.norm(sensor.get_contact_force_matrix(physics_dt)[0,0])
                                    for sensor in sensors)
                    if pad_contact>=5.0:
                        # 실제 그리퍼 위치를 확인해 조기 충돌과 파지 직전 접촉을 구분합니다.
                        remaining=float(np.dot(grasp_goal-(position(actual_tool)+axis*.295),axis))
                        r["approach_contact_force_n"]=float(pad_contact)
                        r["approach_remaining_m"]=remaining
                        targets[0,arm]=robot.get_dof_positions()[0,arm]
                        cmd()
                        if remaining>.007:
                            raise RuntimeError("파지점에 도달하기 전에 핑거가 봉투에 닿았습니다.")
                        break
                else:
                    for _ in range(30):
                        if np.max(np.abs(robot.get_dof_positions()[0,arm]-insertion[-1]))<.025:
                            break
                        await tick(1,True)
                    else:
                        raise RuntimeError("수평 접근 끝점의 관절 오차가 안정되지 않았습니다.")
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
                r["success"]=bool(r.get("lift_m",0)>=r["commanded_rise_m"]-.075 and abs(r["hold_drift_m"])<.03)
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


async def on_play_run():
    try:
        for _ in range(125):
            await app.next_update_async()
            if not timeline.is_playing():
                return
        sim=omni.physics.tensors.create_simulation_view("numpy")
        await run("M0609",sim)
    finally:
        timeline.pause()

async def install():
    import builtins
    key="_echo_m0609_force_play"
    old=getattr(builtins,key,None)
    if old:
        old["subscription"].unsubscribe()
        if old["task"] and not old["task"].done():
            old["task"].cancel()
    bag_path="/World/CurvedGripper_TestBags/M0609"
    assert stage.GetPrimAtPath(bag_path) and stage.GetPrimAtPath("/World/ArmComparison/M0609/Tool_2FGP20")
    timeline.stop()
    for _ in range(12):
        await app.next_update_async()
    bag=stage.GetPrimAtPath(bag_path)
    UsdGeom.Xformable(bag).MakeMatrixXform().Set(Gf.Matrix4d(1).SetTranslate(Gf.Vec3d(.78,0,.225)))
    prepare_contact_reports(stage)
    cell=stage.GetPrimAtPath("/World/ArmComparison/M0609")
    jitter=cell.CreateAttribute("echo:graspDepthJitterM",Sdf.ValueTypeNames.Double,custom=True)
    if not jitter.HasAuthoredValueOpinion():
        jitter.Set(0.0)
    target_force=cell.CreateAttribute("echo:targetPadForceN",Sdf.ValueTypeNames.Double,custom=True)
    if not target_force.HasAuthoredValueOpinion():
        target_force.Set(85.0)
    print("M0609 contact grasp ready: press Play.")
    state={"task":None}
    def on_play(event):
        if event.type!=int(omni.timeline.TimelineEventType.PLAY):
            return
        if omni.usd.get_context().get_stage()!=stage:
            return
        if state["task"] is None or state["task"].done():
            state["task"]=asyncio.ensure_future(on_play_run())
    state["subscription"]=timeline.get_timeline_event_stream().create_subscription_to_pop(on_play,name="Echo Trash M0609 force grasp")
    setattr(builtins,key,state)

asyncio.ensure_future(install())
