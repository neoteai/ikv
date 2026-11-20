"""ARX-5 memory benchmark: probe actual ball-loaded cups, delay, hand over heaviest.
Truth labels are used only in scoring, never to choose the expert's cup.
"""
from .dual_cup_handover_place import *
from .dual_cup_handover_place import Task as CupTask, TaskCfg as CupCfg
from .neosim_mem_cup_observer import MultiCupObserver
from .robot.arx5_cfg import create_arx5_gsmini_dual
from .robot.cartesian import move_cartesian
from .robot.sealed_cup import add_sealed_cup
from .neosim_mem_utils import save_phase, choose_memory_delay
import itertools, os

STARTS=[Pose([.32,y,TABLE_TOP+CUP_HALF+GAP],UPRIGHT) for y in [.12,.25,.38]]
COUNTS=list(itertools.permutations([1,2,3]))
HANDOVER=Pose([.28,.04,.11],UPRIGHT)
PLATE=Pose([.42,.02,TABLE_TOP+PLATE_HALF_Z],UPRIGHT)
PLACE=Pose([.42,.02,TABLE_TOP+2*PLATE_HALF_Z+CUP_HALF+GAP],UPRIGHT)

@configclass
class TaskCfg(CupCfg):
    step_lim=10000
    max_save_frames=10000
    reset_time_limit=3600.

class Task(CupTask):
    def load_robot_and_sensors(self,cfg):
        cfg.robot,cfg.robot_b=create_arx5_gsmini_dual(["camera_depth","tactile_rgb","marker_rgb","marker_motion"])
        self.no_tactile=False
        if cfg.adaptive_grasp_depth_threshold is None:
            cfg.adaptive_grasp_depth_threshold=cfg.robot.adaptive_grasp_depth_threshold
        return cfg

    def __init__(self,cfg,mode="collect",render_mode=None,**kwargs):
        cfg.sim.physics_material.dynamic_friction=2.
        cfg.sim.physics_material.static_friction=2.
        cfg.uipc_sim.contact.default_friction_ratio=2.
        names={f"cup_{i}" for i in range(3)}|{f"ball_{i}" for i in range(6)}|{"target_plate"}|{f"lid_{i}" for i in range(3)}
        self.planner_ignore_actors=names
        BaseTask.__init__(self,cfg,mode,render_mode,**kwargs)
        self._robot_manager.ignore_actors=names
        self._robot_manager_b.ignore_actors=names

    def create_actors(self):
        self.cups=[add_sealed_cup(self,f"cup_{i}",STARTS[i],(CUP_SCALE,)*3,5000.) for i in range(3)]
        self.layout_seed=int(os.environ.get("ARX_LAYOUT_SEED","0"))
        self.balls=[]
        for slot,count in enumerate(COUNTS[self.layout_seed%6]):
            for local in range(count):
                dx,dy=[(-.009,-.006),(.009,-.006),(0.,.011)][local]
                pose=Pose([STARTS[slot].p[0]+dx,STARTS[slot].p[1]+dy,
                    STARTS[slot].p[2]-CUP_HALF+.016],UPRIGHT)
                self.balls.append(self._actor_manager.add_from_usd_file(
                    name=f"ball_{len(self.balls)}",asset_path="BALL.usd",pose=pose,density=7800.))
        self.target_plate=self._actor_manager.add_from_usd_file(name="target_plate",asset_path="PLATE.usd",
            pose=PLATE,density=1e4,constitution_cfg=UipcObjectCfg.AffineBodyConstitutionCfg(kinematic=True))
        self.planner_anchor=self._actor_manager.add_from_usd_file(name="planner_anchor",asset_path="PLATE.usd",
            pose=PLANNER_ANCHOR_POS,density=1e4,constitution_cfg=UipcObjectCfg.AffineBodyConstitutionCfg(kinematic=True))
        self._hide_actor("planner_anchor")

    def _reset_actors(self):
        if int(self.cfg.seed)%6 != self.layout_seed%6:
            raise RuntimeError("Use one fresh process per layout with ARX_LAYOUT_SEED matching --start_seed")
        self.counts=list(COUNTS[int(self.cfg.seed)%6])
        self.target_idx=int(np.argmax(self.counts))
        self.selected_idx=None
        self.force_samples=[]
        self.ball_slots=[]
        k=0
        for i,c in enumerate(self.cups):
            c.set_pose(STARTS[i])
            c.set_color((.75,.75,.72),name=f"OpaqueCup{i}")
            for n in range(self.counts[i]):
                # A triangle on the inner bottom; six physical, dynamic balls total.
                dx,dy=[(-.009,-.006),(.009,-.006),(0.,.011)][n]
                self.balls[k].set_pose(Pose([STARTS[i].p[0]+dx,STARTS[i].p[1]+dy,
                    STARTS[i].p[2]-CUP_HALF+.016],UPRIGHT))
                self.ball_slots.append(i)
                k+=1
        self.cup=self.cups[0]
        self.target_plate.set_pose(PLATE)
        self.memory_delay_steps=choose_memory_delay(int(self.cfg.seed),6)
        self.instruction="Lift each cup to compare its weight. Remember the heaviest cup, then hand it from arm A to arm B and place it on the plate."
        self.metadata["instruction"]=self.instruction
        from scripts.arx5_data_contract import implementation_fingerprint
        self.metadata["implementation_fingerprint"]=implementation_fingerprint()
        self.metadata.update({"benchmark":"neosim_mem_v1","memory_task":"arx5_multi_cup_weight_handover",
            "embodiment":"dual_arx5_gsmini","load_implementation":"six_dynamic_BALL_usd",
            "ball_counts_by_slot":self.counts,"target_slot_idx":self.target_idx,
            "selection_source":"measured_gel_contact_force_world_z",
            "memory_delay_seconds":self.memory_delay_steps*self.cfg.sim.dt,
            "preview_status":"development_not_validated","visual_count_occlusion":"CUP_and_PLATE_single_dynamic_body_runtime_composition",
            "force_score_units":"raw_contact_gradient_world_z_not_calibrated_newtons",
            "gripper_composition":"single_GSmini_replaces_SDK_link6_gripper_geometry",
            "link6_role":"1g_kinematic_mount_frame_not_second_gripper"})
        self.stages={"probe":False,"selected_correct":False,"handover":False,"placed":False}
        self._eval_observer = MultiCupObserver([pose.p for pose in STARTS], HANDOVER.p, PLACE.p, self.target_idx)
        self._observed_step = None
        self._observed_success = False
        self._success_hold_count=0
        self._b_receiving=False
        self._b_staged=False

    def _get_observations(self):
        obs=super()._get_observations()
        self._debug_latest_obs=obs
        if not hasattr(self,"_interarm_guard"):
            from .robot.interarm_clearance import InterArmClearance
            self._interarm_guard=InterArmClearance(self)
        self._interarm_guard.check()
        reference=getattr(self,"_b_feed_reference",None)
        if reference is not None:
            drift=float(np.linalg.norm(self.cup.get_pose().p-reference))
            self.metadata["max_b_feed_cup_drift_m"]=max(self.metadata.get("max_b_feed_cup_drift_m",0.),drift)
            if drift>.008:raise RuntimeError(f"B feed disturbed A-held cup: {drift:.4f} m")
        for name,rm in [("a",self._robot_manager),("b",self._robot_manager_b)]:
            idx=rm.robot.body_names.index("WristCamera")
            z=float(rm.robot.data.body_link_pos_w[0,idx,2].item())
            key=f"min_wrist_camera_height_{name}"
            self.metadata[key]=min(self.metadata.get(key,z),z)
            if z<TABLE_TOP:
                raise RuntimeError(f"Wrist camera {name} below tabletop: {z}")
        if getattr(self,"_b_receiving",False):
            rgb=obs["observation"]["wrist_b"]["rgb"].float()
            threshold=20. if float(rgb.max())>1. else 20./255.
            dark=float((rgb.mean(dim=-1)<threshold).float().mean().item())
            self.metadata["max_b_wrist_black_fraction"]=max(
                self.metadata.get("max_b_wrist_black_fraction",0.),dark)
            if dark>.80:
                raise RuntimeError(f"B wrist camera severely occluded: black_fraction={dark:.3f}")
        return obs

    def pre_move(self):
        self.delay(30)
        print("ARX_READY",self._robot_manager.robot.joint_names,flush=True)
        print("ARX_TCP",self._robot_manager.get_gripper_center_pose(),flush=True)
        self._home_q={s:rm.robot.data.joint_pos[0,rm._arm_ids].clone() for s,rm in [("a",self._robot_manager),("b",self._robot_manager_b)]}

    def _joint_corridor(self,rm,target,tag):
        """Slow quintic interpolation for corridors audited with full robot meshes."""
        import math
        start=rm.robot.data.joint_pos[0,rm._arm_ids].clone()
        target=torch.as_tensor(target,device=rm.device,dtype=start.dtype)
        from .robot.arx5_ik import ArxLocalIK
        limits=ArxLocalIK()
        if np.any(target.cpu().numpy()<limits.lo) or np.any(target.cpu().numpy()>limits.hi):
            raise RuntimeError("Joint corridor exceeds SDK bounds")
        duration=max(2.,1.875*float(torch.max(torch.abs(target-start)))/.8)
        n=math.ceil(duration/self.cfg.sim.dt)
        self.atom_id+=1;self.atom_tag=tag
        for k in range(1,n+1):
            u=k/n;s=10*u**3-15*u**4+6*u**5
            velocity=(target-start)*(30*u**2-60*u**3+30*u**4)/(n*self.cfg.sim.dt)
            rm.set_arm(start+(target-start)*s,velocity)
            self._step(is_save=True)
        self._update_render()

    def planner_robot_obstacles(self,owning):
        if not hasattr(self,"_interarm_guard"):
            from .robot.interarm_clearance import InterArmClearance
            self._interarm_guard=InterArmClearance(self)
        obstacles=self._interarm_guard.planner_obstacles(owning)
        if getattr(self,"_planning_handover_stage",False) and owning is self._robot_manager_b:
            import trimesh
            from curobo.geom.types import Mesh
            hull=trimesh.creation.cylinder(radius=.037,height=.09,sections=24)
            obstacles.append(Mesh(name="held_cup_keepout",pose=self.cup.get_pose().rebase(owning.root_pose).tolist(),vertices=hull.vertices.tolist(),faces=hull.faces.tolist()))
        return obstacles

    def _stage_b_after_a(self):
        rm=self._robot_manager_b
        self.move(self.atom_b.open_gripper(1.),arm="b")
        ad=np.array([-.9659258263,-.2588190451,0.])
        gc=construct_grasp_pose(np.asarray(HANDOVER.p),ad,np.array([0.,0.,-1.]))
        target=rm.gripper_center_to_ee(gc.add_bias((ad*.060).tolist(),coord="world"))
        from .robot.arx5_ik import ArxLocalIK
        q=ArxLocalIK().solve(target.rebase(rm.root_pose).to_transformation_matrix(),[1.351865,1.920661,.445829,1.474837,1.090072,0.])
        if q is None:raise RuntimeError("No bounded B staging configuration")
        from curobo.types.robot import JointState
        from curobo.wrap.reacher.motion_gen import MotionGenPlanConfig
        self._planning_handover_stage=True
        rm.planner.update_world()
        start=JointState.from_position(rm.robot.data.joint_pos[0,rm._arm_ids].reshape(1,-1),joint_names=rm._arm_joint_names)
        goal=JointState.from_position(torch.as_tensor(q,device=rm.device,dtype=torch.float32).reshape(1,-1),joint_names=rm._arm_joint_names)
        result=rm.planner.motion_gen.plan_single_js(start,goal,MotionGenPlanConfig(max_attempts=20,timeout=30.,enable_graph=True,time_dilation_factor=.5))
        self._planning_handover_stage=False
        rm.planner.update_world()
        if not result.success.item():raise RuntimeError("Collision-aware B staging failed: "+str(result.status))
        plan=result.interpolated_plan
        self.atom_id+=1;self.atom_tag="b_collision_aware_stage"
        self._cup_exclusion_arm="b"
        try:
            self.take_dense_action({"arm":{"num_steps":len(plan.position),"position":plan.position,"velocity":plan.velocity},"gripper":None},rm=rm)
        finally:self._cup_exclusion_arm=None
        self._update_render()
        self._b_staged=True
        self.metadata["handover_approach"]="B_collision_aware_minus75deg_horizontal_side_grip"

    def _force_z(self):
        return float(sum(t._get_contact_force().sum(dim=0)[2].item()
            for t in self._tactile_manager.tactiles.values()))

    def _place_inhand(self,rm,atom,target_pose,arm):
        inhand=self.cup.get_pose().rebase(rm.get_gripper_center_pose())
        gc=np.asarray(target_pose.to_transformation_matrix()) @ np.linalg.inv(np.asarray(inhand.to_transformation_matrix()))
        self._cup_exclusion_arm="b" if arm=="a" else "a"
        try:
            move_cartesian(self,rm,rm.gripper_center_to_ee(Pose.from_matrix(gc)),tag="cartesian_place_"+arm)
        finally:self._cup_exclusion_arm=None
        actual=self.cup.get_pose()
        after=actual.rebase(rm.get_gripper_center_pose())
        self.metadata.setdefault("cup_transfers",[]).append({"arm":arm,
            "target":target_pose.tolist(),"actual":actual.tolist(),
            "relative_translation_drift_m":float(np.linalg.norm(after.p-inhand.p))})
        if np.linalg.norm(after.p-inhand.p)>.008:
            raise RuntimeError("Cup slipped or contacted an obstacle during transfer")

    def _probe(self,i):
        self.cup=self.cups[i]
        self._grasp_cup_top_staged(self.atom_a,self._robot_manager,"a",camera_up=(-1.,0.,0.),side=.045,up=.025,close_width=.60)
        move_cartesian(self,self._robot_manager,self._robot_manager.get_ee_pose().add_bias([0,0,.065],coord="world"),tag="probe_lift")
        if self.cup.get_pose().p[2]<STARTS[i].p[2]+.035:
            raise RuntimeError(f"Cup {i} not lifted physically")
        save_phase(self,90,f"settle_probe_{i}")
        samples=[]
        for _ in range(90):
            self.delay(1,is_save=True)
            samples.append(self._force_z())
        self.force_samples.append(samples)
        self._validate_contents(i)
        self.metadata["force_z_samples"]=self.force_samples
        print("ARX_WEIGHT",i,float(np.median(samples)),flush=True)
        self._place_inhand(self._robot_manager,self.atom_a,STARTS[i],"a")
        self.move(self.atom_a.open_gripper(1.),arm="a")
        self.delay(15,is_save=True)
        self.move(self.atom_a.move_by_displacement(z=.04,xyz_coord="world"),arm="a")
        self._joint_corridor(self._robot_manager,self._home_q["a"],"probe_return_home")

    def _validate_contents(self,i):
        cp=self.cups[i].get_pose()
        for b,slot in zip(self.balls,self.ball_slots):
            if slot!=i: continue
            rel=b.get_pose().rebase(cp).p
            if np.linalg.norm(rel[:2])>.033 or not (-CUP_HALF<rel[2]<CUP_HALF):
                raise RuntimeError(f"Ball escaped from cup {i}: {rel}")

    def clean_cache(self,mean_steps=0.,result=None):
        if result=="error":
            import json,time
            debug=self.save_root/"debug";debug.mkdir(exist_ok=True)
            import cv2
            for name in ("head","wrist","wrist_b"):
                if hasattr(self,"_debug_latest_obs"):
                    rgb=self._debug_latest_obs["observation"][name]["rgb"].detach().cpu().numpy()
                    if rgb.max()<=1.:rgb=rgb*255.
                    cv2.imwrite(str(debug/f"seed_{self.cfg.seed}_failure_{name}.png"),cv2.cvtColor(rgb.astype(np.uint8),cv2.COLOR_RGB2BGR))
            self.metadata["failure_robot_links"]={name:dict(zip(rm.robot.body_names,rm.robot.data.body_link_pos_w[0].detach().cpu().tolist()))
                for name,rm in [("a",self._robot_manager),("b",self._robot_manager_b)]}
            self.metadata["failure_joints"]={name:rm.robot.data.joint_pos[0].detach().cpu().tolist() for name,rm in [("a",self._robot_manager),("b",self._robot_manager_b)]}
            self.metadata["failure_step"]=int(self.step_count)
            self.metadata["stages"]=dict(self.stages)
            self.metadata["failure_actor_poses"]={k:a.get_pose().tolist() for k,a in self._actor_manager.actors.items()}
            (debug/f"seed_{self.cfg.seed}_{time.time_ns()}.json").write_text(
                json.dumps(self.metadata,indent=2,default=lambda x:x.tolist() if hasattr(x,"tolist") else str(x)))
        return super().clean_cache(mean_steps=mean_steps,result=result)

    def _secure_grip(self,arm):
        atom=self.atom_a if arm=="a" else self.atom_b
        tm=self._tactile_manager if arm=="a" else self._tactile_manager_b
        key=arm+"_grip_trials"
        self.metadata[key]=[]
        for opening in ([.58,.56,.54] if arm=="a" else [.60,.58,.56,.54,.52]):
            self.move(atom.close_gripper(opening,depth_threshold=None),arm=arm)
            save_phase(self,16,"secure_"+arm+"_grip")
            forces=[float(torch.linalg.vector_norm(t._get_contact_force().sum(dim=0)).item())
                for t in tm.tactiles.values()]
            self.metadata[key].append({"opening":opening,"raw_contact_norms":forces})
            print("ARX_GRIP",arm,opening,forces,flush=True)
            if min(forces)>(.10 if arm=="a" else .05) and opening<=.56:return
        raise RuntimeError(f"Arm {arm} has insufficient bilateral tactile contact")

    def _receive_cup_side(self,atom,rm,arm,approach=(0.,-1.,0.),
                          camera_up=(0.,0.,1.),dz=0.,pre_back=.14,into=.015,
                          open_amt=SIDE_PRE_GRIPPER_OPEN,close_width=SIDE_CLOSE_GRIPPER_POS):
        """Plan to a clear staging pose, then feed B straight into A's cup."""
        self._b_receiving=True
        ad=np.asarray(approach,dtype=float)
        ad/=np.linalg.norm(ad)
        self.move(atom.open_gripper(open_amt),arm=arm)
        target=self.cup.get_pose().add_bias([0.,0.,dz],coord="world")
        gc=construct_grasp_pose(np.asarray(target.p,dtype=float),ad,
                                np.asarray(camera_up,dtype=float))
        gc_pre=gc.add_bias((ad*pre_back).tolist(),coord="world")
        cup_before=self.cup.get_pose()
        if self._b_staged:
            move_cartesian(self,rm,rm.gripper_center_to_ee(gc_pre),tag="b_stage_adjust",speed=.04)
        else:
            raise RuntimeError("B staging must complete before the receive feed")
        cup_after_stage=self.cup.get_pose()
        stage_drift=float(np.linalg.norm(cup_after_stage.p-cup_before.p))
        self.metadata["b_receive_stage_cup_drift_m"]=stage_drift
        if stage_drift>.008:
            raise RuntimeError(f"B staging displaced cup by {stage_drift:.4f} m")
        # Re-read the physical cup pose after staging, avoiding stale goals.
        target=self.cup.get_pose().add_bias([0.,0.,dz],coord="world")
        gc=construct_grasp_pose(np.asarray(target.p,dtype=float),ad,
                                np.asarray(camera_up,dtype=float))
        gc_grip=gc.add_bias(((-ad)*into).tolist(),coord="world")
        self._b_feed_reference=np.asarray(self.cup.get_pose().p).copy()
        try:
            move_cartesian(self,rm,rm.gripper_center_to_ee(gc_grip),
                           tag="b_receive_linear",speed=.04)
        finally:self._b_feed_reference=None
        cup_after_feed=self.cup.get_pose()
        feed_drift=float(np.linalg.norm(cup_after_feed.p-cup_after_stage.p))
        self.metadata["b_receive_feed_cup_drift_m"]=feed_drift
        if feed_drift>.008:
            raise RuntimeError(f"B linear feed displaced cup by {feed_drift:.4f} m")
        self.move(atom.close_gripper(close_width,depth_threshold=None),arm=arm)
        self.delay(8,is_save=True)

    def _play_once(self):
        diagnostic=os.environ.get("ARX_HANDOVER_ONLY")
        if diagnostic is not None:
            self.selected_idx=int(diagnostic)
            self.metadata["diagnostic"]="handover_only_not_a_valid_memory_episode"
            self.metadata["selected_slot_idx"]=self.selected_idx
        else:
            for i in range(3):
                self._probe(i)
                if os.environ.get("ARX_PROBE_ONLY")=="1": return
            for i in range(3): self._validate_contents(i)
            self.stages["probe"]=True
            save_phase(self,self.memory_delay_steps,"memory_delay")
            scores=[abs(float(np.median(s))) for s in self.force_samples]
            self.selected_idx=int(np.argmax(scores))
            self.metadata.update({"measured_weight_scores":scores,"selected_slot_idx":self.selected_idx})
        self.cup=self.cups[self.selected_idx]
        self.stages["selected_correct"]=self.selected_idx==self.target_idx
        self._grasp_cup_top_staged(self.atom_a,self._robot_manager,"a",camera_up=(-1.,0.,0.),side=.045,up=.025,close_width=.58)
        self._secure_grip("a")
        move_cartesian(self,self._robot_manager,self._robot_manager.get_ee_pose().add_bias([0,0,.05],coord="world"),tag="selected_lift")
        # Exit the cup row along X first; never sweep a low-held cup through its neighbours.
        bypass=self.cup.get_pose()
        self._place_inhand(self._robot_manager,self.atom_a,Pose([.21,bypass.p[1],bypass.p[2]],UPRIGHT),"a")
        self._place_inhand(self._robot_manager,self.atom_a,Pose([.21,HANDOVER.p[1],HANDOVER.p[2]],UPRIGHT),"a")
        self._place_inhand(self._robot_manager,self.atom_a,HANDOVER,"a")
        self._stage_b_after_a()
        self._complete_handover()

    def _complete_handover(self):
        self._receive_cup_side(self.atom_b,self._robot_manager_b,"b",approach=(-.9659258263,-.2588190451,0.),
                               camera_up=(0.,0.,-1.),dz=0.,
                               pre_back=.060,into=.0126,open_amt=1.,close_width=.62)
        self._secure_grip("b")
        self._release_arm(self.atom_a,"a",retract=False)
        self._cup_exclusion_arm="a"
        move_cartesian(self,self._robot_manager,
            self._robot_manager.get_ee_pose().add_bias([.015,0.,.01],coord="world"),tag="withdraw_a")
        self._joint_corridor(self._robot_manager,self._home_q["a"],"a_park_after_handover")
        self._cup_exclusion_arm=None
        save_phase(self,60,"b_holds_alone")
        cp=self.cup.get_pose()
        self.stages["handover"]=bool(cp.p[2]>.085 and np.linalg.norm(np.asarray(cp.p[:2])-HANDOVER.p[:2])<.025)
        if not self.stages["handover"]: raise RuntimeError(f"B did not retain cup: position={cp.p.tolist()}, target={HANDOVER.p.tolist()}")
        self._validate_contents(self.selected_idx)
        cp=self.cup.get_pose()
        self._place_inhand(self._robot_manager_b,self.atom_b,cp.add_bias([0,0,.05],coord="world"),"b")
        from scipy.spatial.transform import Rotation
        turned=self.cup.get_pose()
        rotated=Rotation.from_euler("z",75,degrees=True)*Rotation.from_quat(np.roll(turned.q,-1))
        turned=Pose(turned.p,np.roll(rotated.as_quat(),1))
        self._place_inhand(self._robot_manager_b,self.atom_b,turned,"b")
        self._place_inhand(self._robot_manager_b,self.atom_b,Pose(PLACE.p+[0,0,.08],turned.q),"b")
        # Release slightly above the plate instead of forcing the ARX-5 B arm into
        # a low-table posture.  The cup settles onto the plate after opening, while
        # the expert trajectory keeps link3 safely above the tabletop.
        self.metadata["b_release_above_plate_m"]=0.010
        self._place_inhand(self._robot_manager_b,self.atom_b,Pose(PLACE.p+[0,0,.010],self.cup.get_pose().q),"b")
        self.move(self.atom_b.open_gripper(1.),arm="b")
        # Fully open and settle; no extra low-table retreat with a saturated wrist.
        save_phase(self,60,"placed_released")
        for i in range(3): self._validate_contents(i)

    def check_success(self):
        if self.mode == "eval":
            if self._observed_step != self.step_count:
                poses = [cup.get_pose() for cup in self.cups]
                arm_a, arm_b = self._robot_manager, self._robot_manager_b
                def aperture(arm):
                    return float(arm.get_qpos()[0, arm._gripper_ids.cpu()].sum().item() / .078)
                self._observed_success = self._eval_observer.step(
                    [pose.p for pose in poses],
                    [pose.to_transformation_matrix()[2, 2] for pose in poses],
                    aperture(arm_a), aperture(arm_b), arm_b.get_ee_pose().p)
                self._observed_step = self.step_count
            return self._observed_success
        p=self.cup.get_pose()
        self.stages["placed"]=bool(np.linalg.norm(np.array(p.p[:2])-np.array(PLACE.p[:2]))<.035
            and abs(p.p[2]-PLACE.p[2])<.025 and p.to_transformation_matrix()[2,2]>.9
            and self._robot_manager_b.get_gripper_percentage()>.9)
        self.metadata["stages"]=dict(self.stages)
        self.metadata["final_cup_position"]=[float(v) for v in p.p]
        return bool(all(self.stages.values()) and not self._welds)
