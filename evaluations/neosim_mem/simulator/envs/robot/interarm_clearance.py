"""Exact inter-arm triangle-mesh clearance checks for ARX expert data."""
import numpy as np
import trimesh, fcl
from pxr import Usd, UsdGeom
from scipy.spatial.transform import Rotation

class InterArmClearance:
    def __init__(self,task,stage=None,table_surface_z=None):
        self.task=task
        self.managers=[]
        self.names=[]
        self.corners=[]
        self.vertices=[]
        self.hulls=[]
        self.report={}
        if stage is None:
            import omni.usd
            stage=omni.usd.get_context().get_stage()
        cache=UsdGeom.XformCache()
        if table_surface_z is None:
            table_vertices=[]
            table=stage.GetPrimAtPath("/World/envs/env_0/ground_plate")
            for prim in Usd.PrimRange(table,Usd.TraverseInstanceProxies()):
                if prim.IsA(UsdGeom.Mesh):
                    points=UsdGeom.Mesh(prim).GetPointsAttr().Get()
                    if points is not None:
                        table_vertices.append(trimesh.transform_points(np.asarray(points),np.asarray(cache.GetLocalToWorldTransform(prim)).T))
            if not table_vertices:raise RuntimeError("No physical table geometry for clearance validation")
            self.table_z=float(np.concatenate(table_vertices)[:,2].max())
        else:self.table_z=float(table_surface_z)
        for side,rm in [("a",task._robot_manager),("b",task._robot_manager_b)]:
            manager=trimesh.collision.CollisionManager()
            root=rm.cfg.robot.prim_path.replace("env_.*","env_0")
            names=[];corners={};vertices_by_body={};hulls={}
            for name in rm.robot.body_names:
                prim=stage.GetPrimAtPath(root+"/"+name)
                if not prim.IsValid():continue
                inv=cache.GetLocalToWorldTransform(prim).GetInverse()
                parts=[]
                for child in Usd.PrimRange(prim,Usd.TraverseInstanceProxies()):
                    if not child.IsA(UsdGeom.Mesh):continue
                    # USD camera viewport/frustum gizmos are not physical robot geometry.
                    if "OmniverseKitViewportCameraMesh" in str(child.GetPath()):continue
                    mesh=UsdGeom.Mesh(child)
                    vertices=mesh.GetPointsAttr().Get()
                    counts=mesh.GetFaceVertexCountsAttr().Get()
                    indices=mesh.GetFaceVertexIndicesAttr().Get()
                    if vertices is None or counts is None or indices is None:continue
                    faces=[];offset=0
                    for count in counts:
                        polygon=indices[offset:offset+count]
                        faces.extend([[polygon[0],polygon[j],polygon[j+1]] for j in range(1,count-1)])
                        offset+=count
                    if not faces:continue
                    transform=np.asarray(cache.GetLocalToWorldTransform(child)*inv,dtype=float).T
                    v=trimesh.transform_points(np.asarray(vertices,dtype=float),transform)
                    parts.append(trimesh.Trimesh(vertices=v,faces=faces,process=False))
                if parts:
                    combined=trimesh.util.concatenate(parts)
                    manager.add_object(name,combined)
                    vertices_by_body[name]=np.asarray(combined.vertices)
                    hull=combined.convex_hull
                    hulls[name]=(hull.vertices.tolist(),hull.faces.tolist())
                    bounds=combined.bounds
                    corners[name]=np.array([[x,y,z] for x in bounds[:,0] for y in bounds[:,1] for z in bounds[:,2]])
                    names.append(name)
            # Optical centre has a 6 mm exclusion sphere even if its USD has no visible housing.
            manager.add_object("camera_optical_centre",trimesh.creation.icosphere(subdivisions=1,radius=.006))
            self.managers.append(manager);self.names.append(names);self.corners.append(corners);self.vertices.append(vertices_by_body);self.hulls.append(hulls)
            self.report[side]={"mesh_bodies":names,"missing_mesh_bodies":[n for n in rm.robot.body_names if n not in names]}
        if not all(len(names)>=7 for names in self.names):
            raise RuntimeError("Inter-arm mesh coverage is incomplete: "+str(self.report))

    def planner_obstacles(self,owning):
        """Conservative other-arm convex hulls in the planning arm base frame."""
        from curobo.geom.types import Mesh
        k=1 if owning is self.task._robot_manager else 0
        rm=self.task._robot_manager_b if k==1 else self.task._robot_manager
        origin=np.linalg.inv(np.asarray(owning.root_pose.to_transformation_matrix()))
        positions=rm.robot.data.body_link_pos_w[0].detach().cpu().numpy()
        quats=rm.robot.data.body_link_quat_w[0].detach().cpu().numpy()
        result=[]
        for name,(vertices,faces) in self.hulls[k].items():
            i=rm.robot.body_names.index(name);world=np.eye(4)
            world[:3,:3]=Rotation.from_quat(np.roll(quats[i],-1)).as_matrix()
            world[:3,3]=positions[i];local=origin@world
            pose=local[:3,3].tolist()+np.roll(Rotation.from_matrix(local[:3,:3]).as_quat(),1).tolist()
            result.append(Mesh(name="other_arm_"+name,pose=pose,vertices=vertices,faces=faces))
        return result

    def check(self):
        world_bounds=[];table_clearance=float("inf");table_part=None
        for k,(rm,camname) in enumerate([(self.task._robot_manager,"wrist"),(self.task._robot_manager_b,"wrist_b")]):
            bounds={}
            positions=rm.robot.data.body_link_pos_w[0].detach().cpu().numpy()
            quats=rm.robot.data.body_link_quat_w[0].detach().cpu().numpy()
            for name in self.names[k]:
                i=rm.robot.body_names.index(name)
                transform=np.eye(4)
                transform[:3,:3]=Rotation.from_quat(np.roll(quats[i],-1)).as_matrix()
                transform[:3,3]=positions[i]
                self.managers[k].set_transform(name,transform)
                vertices=trimesh.transform_points(self.corners[k][name],transform)
                bounds[name]=(vertices.min(0),vertices.max(0))
                if name not in ("base_link","link1"):
                    z=self.vertices[k][name]@transform[2,:3]+transform[2,3]
                    gap=float(z.min())-self.table_z
                    if gap<table_clearance:table_clearance,table_part=gap,(k,name)
            camera=self.task._camera_manager.cameras[camname]
            transform=np.eye(4)
            transform[:3,3]=camera.data.pos_w[0].detach().cpu().numpy()
            self.managers[k].set_transform("camera_optical_centre",transform)
            p=transform[:3,3]
            bounds["camera_optical_centre"]=(p-.006,p+.006)
            world_bounds.append(bounds)
        distance=float("inf");names=None
        request=fcl.DistanceRequest(enable_signed_distance=False)
        for a,(alo,ahi) in world_bounds[0].items():
            for b,(blo,bhi) in world_bounds[1].items():
                # AABB separation is a conservative lower bound, so distant pairs
                # need no triangle traversal. Nearby pairs retain exact geometry.
                gap=float(np.linalg.norm(np.maximum(np.maximum(alo-bhi,blo-ahi),0.)))
                if gap<.020:
                    gap=float(fcl.distance(self.managers[0]._objs[a]["obj"],self.managers[1]._objs[b]["obj"],request,fcl.DistanceResult()))
                if gap<distance:distance,names=gap,(a,b)
        metadata=self.task.metadata
        excluded=getattr(self.task,"_cup_exclusion_arm",None)
        if excluded in ("a","b"):
            k=0 if excluded=="a" else 1
            cp=self.task.cup.get_pose()
            rotation=Rotation.from_quat(np.roll(cp.q,-1)).as_matrix()
            cup=fcl.CollisionObject(fcl.Cylinder(.037,.09),fcl.Transform(rotation,np.asarray(cp.p)))
            extent=np.abs(rotation)@np.array([.037,.037,.045]);clo=np.asarray(cp.p)-extent;chi=np.asarray(cp.p)+extent
            distances=[]
            for name,obj in self.managers[k]._objs.items():
                lo,hi=world_bounds[k][name]
                gap=float(np.linalg.norm(np.maximum(np.maximum(clo-hi,lo-chi),0.)))
                if gap<.020:gap=float(fcl.distance(cup,obj["obj"],request,fcl.DistanceResult()))
                distances.append((gap,name))
            cup_gap,cup_part=min(distances)
            metadata["cup_clearance_method"]="aabb_lower_bound_exact_triangles_within_20mm"
            metadata["min_cup_other_arm_clearance_m"]=min(metadata.get("min_cup_other_arm_clearance_m",float("inf")),cup_gap)
            if cup_gap<.001:raise RuntimeError(f"Cup/unintended arm clearance below 1 mm: {cup_gap} m, arm={excluded}, part={cup_part}")
        metadata["table_surface_z_m"]=self.table_z
        metadata["min_robot_table_clearance_m"]=min(metadata.get("min_robot_table_clearance_m",float("inf")),table_clearance)
        if table_clearance<.001:
            raise RuntimeError(f"Robot/table clearance below 1 mm: {table_clearance:.6f} m, part={table_part}")
        metadata["interarm_geometry_coverage"]=self.report
        metadata["interarm_clearance_method"]="world_aabb_lower_bound_and_exact_triangles_within_20mm"
        if distance<metadata.get("min_interarm_clearance_lower_bound_m",float("inf")):
            metadata["min_interarm_clearance_lower_bound_m"]=distance
            metadata["closest_interarm_pair"]=list(names)
            metadata["closest_interarm_step"]=int(self.task.step_count)
        if distance<.003:
            raise RuntimeError(f"Inter-arm mesh clearance below 3 mm: {distance:.6f} m, pair={names}")
