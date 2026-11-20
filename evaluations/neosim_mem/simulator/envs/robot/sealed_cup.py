"""Physical sealed cup composed at spawn time from existing CUP + PLATE tet meshes.
No new USD asset, no kinematic lid follower, and no robot-object weld.
The cap and cup form one dynamic affine body; contained balls remain independent.
"""
import numpy as np
from pxr import Usd, UsdGeom, Vt
from ..utils.actor import Actor
from .._global import OBJECTS_ROOT

def _first_mesh(root):
    return next(p for p in Usd.PrimRange(root) if p.IsA(UsdGeom.Mesh))

class SealedCupActor(Actor):
    def __init__(self,task,cfg):
        original_spawn=cfg.spawn.func
        def spawn(prim_path,spawn_cfg,**kwargs):
            root=original_spawn(prim_path,spawn_cfg,**kwargs)
            mesh=_first_mesh(root)
            source=Usd.Stage.Open(str(OBJECTS_ROOT/"PLATE.usd"))
            cap=_first_mesh(source.GetDefaultPrim())
            scale=np.asarray(spawn_cfg.scale,dtype=float)
            cap_scale=np.array([.36,.36,.30])/scale
            cp=np.asarray(mesh.GetAttribute("tet_points").Get(),dtype=np.float32)
            lp=np.asarray(cap.GetAttribute("tet_points").Get(),dtype=np.float32)*cap_scale
            shift=float(cp[:,2].max()+.0001-lp[:,2].min())
            lp[:,2]+=shift
            ct=np.asarray(mesh.GetAttribute("tet_indices").Get(),dtype=np.uint32).reshape(-1,4)
            lt=np.asarray(cap.GetAttribute("tet_indices").Get(),dtype=np.uint32).reshape(-1,4)+len(cp)
            sp=np.asarray(mesh.GetAttribute("tet_surf_points").Get(),dtype=np.float32)
            sl=np.asarray(cap.GetAttribute("tet_surf_points").Get(),dtype=np.float32)*cap_scale
            sl[:,2]+=shift
            st=np.asarray(mesh.GetAttribute("tet_surf_indices").Get(),dtype=np.uint32).reshape(-1,3)
            tl=np.asarray(cap.GetAttribute("tet_surf_indices").Get(),dtype=np.uint32).reshape(-1,3)+len(sp)
            mesh.GetAttribute("tet_points").Set(Vt.Vec3fArray.FromNumpy(np.vstack([cp,lp]).astype(np.float32)))
            mesh.GetAttribute("tet_indices").Set(Vt.UIntArray.FromNumpy(np.vstack([ct,lt]).reshape(-1)))
            mesh.GetAttribute("tet_surf_points").Set(Vt.Vec3fArray.FromNumpy(np.vstack([sp,sl]).astype(np.float32)))
            mesh.GetAttribute("tet_surf_indices").Set(Vt.UIntArray.FromNumpy(np.vstack([st,tl]).reshape(-1)))
            print("SEALED_CUP_COMPOSED",str(root.GetPath()),"tetrahedra",len(ct)+len(lt),flush=True)
            return root
        cfg.spawn.func=spawn
        super().__init__(task,cfg)

def add_sealed_cup(task,name,pose,scale,density):
    actor=SealedCupActor.from_usd_file(task,name,"CUP.usd",pose,scale=scale,density=density)
    task._actor_manager.actors[name]=actor
    return actor
