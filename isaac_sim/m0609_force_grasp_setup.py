import asyncio, math
from pathlib import Path
import omni.usd, omni.timeline, omni.kit.app
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, PhysxSchema

ctx=omni.usd.get_context(); stage=ctx.get_stage(); timeline=omni.timeline.get_timeline_interface()
import os
repo=Path(os.environ["ECHO_TRASH_REPO"]).expanduser().resolve()
robot_usd=Path(os.environ["ECHO_M0609_USD"]).expanduser().resolve()
assert robot_usd.is_file(),robot_usd
root=repo
grp=repo/'assets/robots/grippers/2fgp20_custom/2fgp20_curved_gripper.usd'
bag_usd=repo/'assets/props/full_trash_bag_tied/full-trash-bag-tied.usd'
robots=[('M0609',str(robot_usd),'/Root/m0609','tool0',(0.,0.))]
assert grp.is_file() and bag_usd.is_file()
print('stage',stage.GetRootLayer().identifier, 'world', [q.GetName() for q in stage.GetPrimAtPath('/World').GetChildren()] if stage.GetPrimAtPath('/World') else [])
assert all((root/f).is_file() for _,f,_,_,_ in robots)

def world(p): return UsdGeom.XformCache().GetLocalToWorldTransform(p)
def add_ref(path,file,source=None):
 p=UsdGeom.Xform.Define(stage,path).GetPrim()
 if source: p.GetReferences().AddReference(str(file),Sdf.Path(source))
 else: p.GetReferences().AddReference(str(file))
 vs=p.GetVariantSets()
 if 'PhysX' in vs.GetNames(): vs.SetSelection('PhysX','Enabled')
 return p
def set_vec_attr(prim,attr,val):
 a=prim.GetAttribute(attr)
 if not a: raise RuntimeError(f'missing {attr} at {prim.GetPath()}')
 a.Set(val)
def set_joint_frame(j,n,pose,body):
 local=pose*world(body).GetInverse()
 getattr(j,f'CreateLocalPos{n}Attr')().Set(Gf.Vec3f(local.ExtractTranslation()))
 q=local.ExtractRotationQuat(); getattr(j,f'CreateLocalRot{n}Attr')().Set(Gf.Quatf(q.GetReal(),Gf.Vec3f(q.GetImaginary())))
def find_link(model,name):
 found=[p for p in Usd.PrimRange(model) if p.GetName()==name]
 assert found,(model.GetPath(),name)
 # Prefer the physical link, not a visual-only frame with the same name.
 return next((p for p in found if p.HasAPI(UsdPhysics.RigidBodyAPI)),found[0])
def build_bag(path,center):
 bag=UsdGeom.Xform.Define(stage,path).GetPrim()
 t=UsdGeom.Xformable(bag).AddTranslateOp(); t.Set(Gf.Vec3d(*center))
 r=UsdGeom.Xformable(bag).AddRotateXYZOp(); r.Set(Gf.Vec3f(0)) # 봉투를 바닥에 세웁니다.
 UsdPhysics.RigidBodyAPI.Apply(bag)
 UsdPhysics.MassAPI.Apply(bag).CreateMassAttr(5.0)
 model=UsdGeom.Xform.Define(stage,path.AppendChild('TiedBagModel')).GetPrim(); model.GetReferences().AddReference(str(bag_usd))
 asset=Usd.Stage.Open(str(bag_usd)); src=asset.GetDefaultPrim()
 bbox=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default','render','proxy']).ComputeLocalBound(src).ComputeAlignedRange()
 mn,mx=bbox.GetMin(),bbox.GetMax(); source_mid=(mn+mx)*.5
 rot=Gf.Matrix4d(1).SetRotate(Gf.Rotation(Gf.Vec3d(1,0,0),90))
 # 에셋 축을 봉투의 세 변에 맞춘 뒤 정확히 0.27×0.27×0.45 m로 축척합니다.
 source_size=Gf.Vec3d(mx[0]-mn[0],mx[2]-mn[2],mx[1]-mn[1])
 factors=Gf.Vec3d(.27/source_size[0],.27/source_size[1],.45/source_size[2])
 scale=Gf.Matrix4d(1).SetScale(factors)
 rotated_mid=rot.Transform(source_mid)
 shift=Gf.Matrix4d(1).SetTranslate(-scale.Transform(rotated_mid))
 UsdGeom.Xformable(model).MakeMatrixXform().Set(rot*scale*shift)
 body=stage.GetPrimAtPath(str(model.GetPath())+'/Bag_body/Bag_body')
 assert body and body.IsA(UsdGeom.Mesh),str(model.GetPath())
 UsdPhysics.CollisionAPI.Apply(body).CreateCollisionEnabledAttr(True)
 UsdPhysics.MeshCollisionAPI.Apply(body).CreateApproximationAttr('convexHull')
 bag.SetDisplayName('20L · 5 kg')
 return bag,t

floor=UsdGeom.Cube.Define(stage,'/World/BlueGridGround/Floor')
floor.CreateSizeAttr(1)
xf=UsdGeom.XformCommonAPI(floor)
xf.SetTranslate(Gf.Vec3d(0,0,-.025))
xf.SetScale(Gf.Vec3f(20,20,.05))
floor.CreateDisplayColorAttr([Gf.Vec3f(.12,.35,.65)])
UsdPhysics.CollisionAPI.Apply(floor.GetPrim())
if not any(p.IsA(UsdPhysics.Scene) for p in stage.Traverse()):
 UsdPhysics.Scene.Define(stage,'/World/PhysicsScene')
grid=UsdGeom.BasisCurves.Define(stage,'/World/BlueGridGround/Grid')
grid.CreateTypeAttr('linear')
grid.CreatePointsAttr([Gf.Vec3f(*p) for i in range(-10,11) for p in [(i,-10,.001),(i,10,.001),(-10,i,.001),(10,i,.001)]])
grid.CreateCurveVertexCountsAttr([2]*42)
grid.CreateWidthsAttr([.018])
grid.SetWidthsInterpolation('constant')
grid.CreateDisplayColorAttr([Gf.Vec3f(.5,.72,.94)])
async def setup():
 try:
  timeline.stop()
  for _ in range(8): await omni.kit.app.get_app().next_update_async()
  # 이전 시험 로봇과 모든 용량의 봉투만 정리하고, 기존 월드/바닥은 유지합니다.
  for p in ('/World/ArmComparison/M0609','/World/CurvedGripper_TestBags/M0609'):
   if stage.GetPrimAtPath(p): stage.RemovePrim(p)
  arm_group=UsdGeom.Xform.Define(stage,'/World/ArmComparison').GetPrim()
  bag_group=UsdGeom.Xform.Define(stage,'/World/CurvedGripper_TestBags').GetPrim()
  report=[]
  for name,relative,source,flange_name,(x,y) in robots:
   cell=UsdGeom.Xform.Define(stage,f'/World/ArmComparison/{name}').GetPrim()
   UsdGeom.XformCommonAPI(cell).SetTranslate(Gf.Vec3d(x,y,0.))
   model=add_ref(cell.GetPath().AppendChild('Model'),root/relative,source)
   flange=find_link(model,flange_name)
   # 로봇 종류마다 베이스 링크 경로가 달라도 그 링크의 바닥면을 z=0에 맞춥니다.
   base=find_link(model,'base_link')
   box=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default','render','proxy']).ComputeWorldBound(base).ComputeAlignedRange()
   base_bottom=float(box.GetMin()[2])
   UsdGeom.XformCommonAPI(cell).SetTranslate(Gf.Vec3d(x,y,-base_bottom))
   base_xf=world(base); base_pos=base_xf.ExtractTranslation()
   forward=base_xf.TransformDir(Gf.Vec3d(1,0,0)); forward.Normalize()
   # 동일한 A안 곡면 핑거 2FGP20을 각 로봇 플랜지에 고정합니다.
   tool=add_ref(cell.GetPath().AppendChild('Tool_2FGP20'),grp)
   mount=world(flange)
   if name=='M0609':
    m=Gf.Matrix4d(0,0,1,0,0,1,0,0,-1,0,0,0,0,0,0,1); mount=m*mount
   UsdGeom.Xformable(tool).MakeMatrixXform().Set(mount*world(cell).GetInverse())
   housing=tool.GetChild('Housing'); assert housing and housing.HasAPI(UsdPhysics.RigidBodyAPI),(name,'gripper housing missing')
   joint=UsdPhysics.FixedJoint.Define(stage,cell.GetPath().AppendChild('WristMount'))
   wrist=flange
   while wrist and not wrist.HasAPI(UsdPhysics.RigidBodyAPI): wrist=wrist.GetParent()
   assert wrist
   joint.CreateBody0Rel().SetTargets([wrist.GetPath()]); joint.CreateBody1Rel().SetTargets([housing.GetPath()])
   set_joint_frame(joint,0,mount,wrist); set_joint_frame(joint,1,mount,housing)
   joint.CreateCollisionEnabledAttr(False)
   assert sum(1 for p in Usd.PrimRange(tool) if p.IsA(UsdPhysics.PrismaticJoint))==2,(name,'finger joints')
   # 봉투 중심은 베이스 링크 +X 전방 1.2 m, 하단은 기존 바닥 z=0에 둡니다.
   bag_center=(float(base_pos[0]+forward[0]*.78),float(base_pos[1]+forward[1]*.78),.135)
   bag,_=build_bag(bag_group.GetPath().AppendChild(name),bag_center)
   cache=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default','render','proxy'])
   bounds=cache.ComputeWorldBound(bag.GetChild('TiedBagModel')).ComputeAlignedRange()
   bmin,bmax=bounds.GetMin(),bounds.GetMax()
   if abs(float(bmin[2]))>.001:
    old=bag.GetAttribute('xformOp:translate').Get()
    bag.GetAttribute('xformOp:translate').Set(Gf.Vec3d(old[0],old[1],old[2]-float(bmin[2])))
    cache=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default','render','proxy']); bounds=cache.ComputeWorldBound(bag.GetChild('TiedBagModel')).ComputeAlignedRange(); bmin,bmax=bounds.GetMin(),bounds.GetMax()
   bag.SetDisplayName(f'{name} 앞 20L · 5 kg')
   meshes=sum(1 for p in Usd.PrimRange(model,Usd.TraverseInstanceProxies()) if p.IsA(UsdGeom.Mesh) and UsdGeom.Imageable(p).ComputeVisibility()!=UsdGeom.Tokens.invisible)
   joints=sum(1 for p in Usd.PrimRange(model) if p.IsA(UsdPhysics.RevoluteJoint))
   report.append(f'{name}: base=({float(base_pos[0]):.2f},{float(base_pos[1]):.2f},0), forward=({float(forward[0]):.2f},{float(forward[1]):.2f}), visible_meshes={meshes}, arm_joints={joints}, bag_center=({(float(bmin[0])+float(bmax[0]))/2:.2f},{(float(bmin[1])+float(bmax[1]))/2:.2f},{(float(bmin[2])+float(bmax[2]))/2:.2f}), bag_bbox=({float(bmax[0]-bmin[0]):.2f},{float(bmax[1]-bmin[1]):.2f},{float(bmax[2]-bmin[2]):.2f}), bottom_z={float(bmin[2]):.4f}, mass=5kg')
  from omni.kit.viewport.utility import frame_viewport_prims
  frame_viewport_prims(prims=['/World/ArmComparison','/World/CurvedGripper_TestBags'])

  print('READY',ctx.get_stage_id(),'\n'+'\n'.join(report))
 except Exception:
  import traceback
  Path("/tmp/echo-reload-m0609-error.txt").write_text(traceback.format_exc())
  print("SETUP_ERROR",traceback.format_exc())
asyncio.ensure_future(setup())
