import asyncio,json,traceback
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
import omni.usd,omni.timeline,omni.kit.app,omni.physics.tensors
from pxr import Gf,Usd,UsdGeom,UsdPhysics,PhysxSchema,PhysicsSchemaTools
import omni.physx
stage=omni.usd.get_context().get_stage()
timeline=omni.timeline.get_timeline_interface()
app=omni.kit.app.get_app()
from tempfile import gettempdir
out=Path(gettempdir()) / "echo_m1013_play_lift.json"
data={}
def bag_size(bag):
    """시험 봉투의 USD 형상에서 현재 외형 치수를 읽습니다."""
    model=bag.GetChild("TiedBagModel")
    if not model:
        raise RuntimeError("시험 봉투 형상을 찾지 못했습니다.")
    cache=UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "proxy"])
    return cache.ComputeRelativeBound(model, bag).ComputeAlignedRange().GetSize()


def closure_target(width, lower, upper):
    # 검증된 20L 목표에서 폭 차이를 양쪽 슬라이드에 절반씩 반영합니다.
    if not .165 <= width <= .275:
        raise ValueError(f"지원 범위를 벗어난 시험 봉투 폭: {width:.3f} m")
    return float(np.clip(.08 + (.27 - width) / 2, lower, upper))


def mat(pos,quat):
    m=np.eye(4); m[:3,:3]=Rotation.from_quat(quat).as_matrix(); m[:3,3]=pos
    return m
def anchor(j,n):
    q=getattr(j,f"GetLocalRot{n}Attr")().Get()
    return mat(getattr(j,f"GetLocalPos{n}Attr")().Get(),[*q.GetImaginary(),q.GetReal()])
def rigid_pose(view):
    p=view.get_transforms()[0]
    return mat(p[:3],p[3:])
async def run():
    try:
        bag_path="/World/CurvedGripper_TestBags/M1013_Row2"
        contacts=[]
        def record(headers, points):
            for h in headers:
                actors=[str(PhysicsSchemaTools.intToSdfPath(i)) for i in (h.actor0,h.actor1)]
                if bag_path in actors:
                    shapes=[str(PhysicsSchemaTools.intToSdfPath(i)) for i in (h.collider0,h.collider1)]
                    if shapes not in contacts and len(contacts)<30: contacts.append(shapes)
        subscription=omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(record)
        for _ in range(125):
            await app.next_update_async()
            if not timeline.is_playing(): return
        sim=omni.physics.tensors.create_simulation_view("numpy")
        for label,direction in [("M1013",1)]:
            r=data[label]={}
            try:
                root=f"/World/ArmComparison/{label}_Row2"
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
                mount=UsdPhysics.Joint.Get(stage,tool+"/WristMount")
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
                obj=sim.create_rigid_body_view(f"/World/CurvedGripper_TestBags/{label}_Row2")
                def position(body): return body.get_transforms()[0,:3].copy()
                initial=position(obj)
                r["start"]=initial.tolist()
                q=targets[0,arm].astype(float)
                r["tool_fk_error_m"]=float(np.linalg.norm(fk(q)[:3,3]-rigid_pose(actual_tool)[:3,3]))
                assert r["tool_fk_error_m"]<.035,"joint kinematics do not match"
                orientation=Rotation.from_euler("z",-45 if label=="M1013" else 0,degrees=True).as_matrix()
                # 손가락 사이 중심을 실물 패드가 있는 높이로 맞춘다.
                def solve(point, seed):
                    goal=np.array(point)-orientation[:,0]*.295
                    def err(a):
                        m=fk(a)
                        return np.r_[m[:3,3]-goal,.4*Rotation.from_matrix(orientation.T@m[:3,:3]).as_rotvec()]
                    guesses=[seed,np.zeros(6),[0,-1.4,1.6,-1.7,1.5,0],[2.9,-1.2,1.6,-1.7,1.5,0],[-2,-.7,-1.4,1,1.5,0]]
                    sols=[least_squares(err,g,max_nfev=95) for g in guesses]
                    sol=[seed+((s.x-seed+np.pi)%(2*np.pi)-np.pi) for s in sols if np.linalg.norm(err(s.x))<.007]
                    assert sol, f"IK unavailable for {point}"
                    return min(sol,key=lambda v:np.linalg.norm(v-seed))
                x,y,z=map(float,initial)
                center=np.array([x,y,z])
                axis=orientation[:,0]
                pre=center-.25*axis
                plan=[]
                for point in (pre+[0,0,.22],pre):
                    q=solve(point,q)
                    plan.append(q)
                insertion=[]
                for dist in np.linspace(.25,0,11)[1:]:
                    q=solve(center-dist*axis,q)
                    insertion.append(q)
                lift_path=[]
                for delta in np.arange(.05,.86,.05):
                    try:
                        q=solve((x,y,z+delta),q)
                    except AssertionError:
                        break
                    lift_path.append((float(delta),q))
                assert lift_path,"no feasible upward path"
                r["planned"]=True
                async def tick(n,protect=False):
                    for _ in range(n):
                        await app.next_update_async()
                        assert timeline.is_playing(),"simulation paused externally"
                        if protect:
                            assert np.linalg.norm(position(obj)-initial)<.025,f"target displaced during approach: {position(obj)-initial}, tool position {position(actual_tool)}"
                async def go(q,protect=False):
                    a=robot.get_dof_positions()[0,arm].copy()
                    for f in np.linspace(0,1,64):
                        targets[0,arm]=a+(q-a)*f*f*(3-2*f); cmd()
                        await tick(1,protect)
                    for _ in range(110):
                        await tick(1,protect)
                        residual=np.max(np.abs(robot.get_dof_positions()[0,arm]-q))
                        if residual<.025: break
                    else:
                        raise RuntimeError(f"arm tracking error: {residual:.3f} rad")
                async def grip(a):
                    targets[0,fingers]=[a,-a]; cmd()
                    await tick(45)
                await grip(0)
                r["step"]="approach"
                r["step"]="pre-approach"
                await go(plan[0],True)
                r["step"]="side alignment"
                await go(plan[1],True)
                r["step"]="horizontal insertion"
                for n,goal in enumerate(insertion,1):
                    r["insertion_step"]=n
                    await go(goal,True)
                r["step"]="close"
                size=bag_size(stage.GetPrimAtPath(bag_path))
                width=min(size[0],size[1])
                limits=robot.get_dof_limits()[0,fingers]
                close=closure_target(width,max(limits[0,0],-limits[1,1]),min(limits[0,1],-limits[1,0]))
                r["bag_width_m"]=float(width)
                r["close_target_each_m"]=close
                await grip(close)
                r["finger_m"]=robot.get_dof_positions()[0,fingers].tolist()
                r["before_lift"]=position(obj).tolist()
                r["requested_rise_m"]=lift_path[-1][0]
                out.write_text(json.dumps(data,indent=2))
                for delta,goal in lift_path:
                    limits=robot.get_dof_limits()[0,arm]
                    if np.any(goal<limits[:,0]) or np.any(goal>limits[:,1]): break
                    await go(goal)
                    actual=position(obj)
                    r["lift_m"]=float(actual[2]-z)
                    r["height_center_m"]=float(actual[2])
                    r["height_top_m"]=float(actual[2]+size[2]/2)
                    out.write_text(json.dumps(data,indent=2))
                    assert r["lift_m"]>delta-.045 and np.linalg.norm(actual[:2]-initial[:2])<.065,"box slipped or did not follow"
                r["success"]=True
            except Exception:
                r["error"]=traceback.format_exc().strip().splitlines()[-1]
            out.write_text(json.dumps(data,indent=2))
    except Exception:
        data["error"]=traceback.format_exc()
    finally:
        data["contacts"]=locals().get("contacts",[])
        data["done"]=True
        out.write_text(json.dumps(data,indent=2))
        timeline.pause()
# Play 이벤트에서 시뮬레이션이 시작될 때 한 번만 인양합니다.
async def install():
    import builtins
    key="_echo_m1013_play_lift"
    previous=getattr(builtins,key,None)
    if previous:
        previous["subscription"].unsubscribe()
        if previous.get("task") and not previous["task"].done():
            previous["task"].cancel()
            await asyncio.sleep(0)
    model=stage.GetPrimAtPath("/World/ArmComparison/M1013_Row2")
    bag=stage.GetPrimAtPath("/World/CurvedGripper_TestBags/M1013_Row2")
    if not model or not bag:
        raise RuntimeError("현재 월드에서 두산 로봇과 시험 봉투를 찾지 못했습니다.")
    timeline.stop()
    for _ in range(8): await app.next_update_async()
    x,y,_=UsdGeom.XformCache().GetLocalToWorldTransform(model).ExtractTranslation()
    UsdGeom.XformCommonAPI(bag).SetTranslate(Gf.Vec3d(x+.70710678,y-.70710678,.01+bag_size(bag)[2]/2))
    PhysxSchema.PhysxContactReportAPI.Apply(bag).CreateThresholdAttr(0.)
    UsdPhysics.FilteredPairsAPI.Apply(bag).CreateFilteredPairsRel().AddTarget("/World/defaultGroundPlane/collisionPlane")
    session={"armed":True,"task":None}
    def on_timeline(event):
        if omni.usd.get_context().get_stage() != stage:
            return
        if event.type==int(omni.timeline.TimelineEventType.STOP):
            session["armed"]=True
        if event.type==int(omni.timeline.TimelineEventType.PLAY) and session["armed"]:
            if session["task"] is None or session["task"].done():
                session["armed"]=False
                data.clear()
                session["task"]=asyncio.ensure_future(run())
    stream=timeline.get_timeline_event_stream()
    session["subscription"]=stream.create_subscription_to_pop(on_timeline,name="Echo Trash M1013 Play Lift")
    setattr(builtins,key,session)
    Path(gettempdir(), "echo_m1013_play_ready.txt").write_text(str(omni.usd.get_context().get_stage_id()))

asyncio.ensure_future(install())
