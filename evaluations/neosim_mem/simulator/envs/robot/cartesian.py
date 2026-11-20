"""Straight Cartesian motion for clear, task-defined transfer corridors."""
import math
import numpy as np
import torch
from scipy.spatial.transform import Rotation, Slerp
from ..utils.transforms import Pose

def _continuous_ik(task,rm,target,force_local=False):
    # A nearby knot should stay on the current bounded IK branch. The exact
    # URDF local solver is faster and avoids global-solver branch jumps.
    if not hasattr(rm,"_local_arx_ik"):
        from .arx5_ik import ArxLocalIK
        rm._local_arx_ik=ArxLocalIK()
    seed=rm.robot.data.joint_pos[0,rm._arm_ids].detach().cpu().numpy()
    solution=rm._local_arx_ik.solve(target.rebase(rm.root_pose).to_transformation_matrix(),seed)
    if solution is not None:
        task.metadata["continuous_local_ik_knots"]=task.metadata.get("continuous_local_ik_knots",0)+1
        return {"status":"Success","position":torch.as_tensor(solution,device=rm.device,dtype=rm.robot.data.joint_pos.dtype)}
    if force_local:return {"status":"Fail","position":None}
    task.metadata["global_ik_fallbacks"]=task.metadata.get("global_ik_fallbacks",0)+1
    return rm.solve_ik(target)

def move_cartesian(task,rm,target,tag="cartesian_transfer",speed=.12):
    if not task.plan_success: raise RuntimeError("Previous motion failed")
    start=rm.get_ee_pose()
    p0=np.asarray(start.p,dtype=float);p1=np.asarray(target.p,dtype=float)
    rotations=Rotation.from_quat([np.roll(start.q,-1),np.roll(target.q,-1)])
    angle=(rotations[0].inv()*rotations[1]).magnitude()
    n=max(20,math.ceil(1.875*np.linalg.norm(p1-p0)/speed/task.cfg.sim.dt),
        math.ceil(1.875*angle/.8/task.cfg.sim.dt))
    slerp=Slerp([0.,1.],rotations)
    lo=torch.tensor([-3.14,-.05,-.1,-1.6,-1.57,-2.],device=rm.device)
    hi=torch.tensor([2.618,3.5,3.2,1.55,1.57,2.],device=rm.device)
    task.atom_id+=1;task.atom_tag=tag
    # Solve at <=4-step knots, then interpolate joints only within this tiny interval.
    # This avoids running the GPU IK solver at every physics step; not a free arc planner.
    for begin in range(0,n,4):
        k=min(begin+4,n);span=k-begin
        u=k/n;s=10*u**3-15*u**4+6*u**5
        q=np.roll(slerp(s).as_quat(),1)
        target_k=Pose((p0+(p1-p0)*s).tolist(),q.tolist())
        ik=_continuous_ik(task,rm,target_k)
        if ik["status"]!="Success":raise RuntimeError(f"Cartesian IK failed: {tag} {k}/{n}")
        joints=ik["position"]
        prev=rm.robot.data.joint_pos[0,rm._arm_ids].clone()
        vel=(joints-prev)/(task.cfg.sim.dt*span)
        if torch.any(joints<lo-.002) or torch.any(joints>hi+.002):
            raise RuntimeError("Cartesian IK exceeded SDK limits")
        max_vel=torch.tensor([5.,5.,5.5,5.5,5.,5.],device=rm.device)
        if torch.any(torch.abs(vel)>max_vel):
            local=_continuous_ik(task,rm,target_k,force_local=True)
            if local["status"]=="Success":
                joints=local["position"];vel=(joints-prev)/(task.cfg.sim.dt*span)
            if local["status"]!="Success" or torch.any(torch.abs(vel)>max_vel):
                raise RuntimeError(f"Cartesian IK discontinuity: {torch.max(torch.abs(vel)).item()} rad/s")
        for sub in range(1,span+1):
            rm.set_arm(prev+(joints-prev)*(sub/span),vel)
            task._step(is_save=True)
        error=float(np.linalg.norm(np.asarray(rm.get_ee_pose().p)-np.asarray(target_k.p)))
        task.metadata["max_cartesian_knot_error_m"]=max(task.metadata.get("max_cartesian_knot_error_m",0.),error)
        if error>.003:
            # Correct at this knot before advancing; 5 mm is below the 40 mm corridor margin.
            for _ in range(2):
                correction=_continuous_ik(task,rm,target_k)
                if correction["status"]!="Success":break
                rm.set_arm(correction["position"],torch.zeros_like(correction["position"]))
                task._step(is_save=True)
                error=float(np.linalg.norm(np.asarray(rm.get_ee_pose().p)-np.asarray(target_k.p)))
                if error<=.003:break
        if error>.005:raise RuntimeError(f"Cartesian tracking error after correction: {error} m")
    task._update_render()
