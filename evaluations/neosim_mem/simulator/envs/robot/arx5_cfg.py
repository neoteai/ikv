"""ARX X5 with existing virtual GSmini fingers; no claim of hardware gripper parity."""
from pathlib import Path
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from .robot_cfg import create_franka_gsmini_gripper

def create_arx5_gsmini_dual(data_type):
    result=[]
    for suffix,y in [("",.27),("_b",-.27)]:
        cfg=create_franka_gsmini_gripper(data_type,prim_path="/World/envs/env_.*/Robot"+suffix,
            base_pos=(0.,y,0.),name_suffix=suffix)
        cfg.robot_type="arx5"
        cfg.robot.spawn.usd_path=str(Path(__file__).resolve().parents[2]/"assets/robots/arx5/X5_gsmini.usd")
        cfg.robot.spawn.articulation_props.enabled_self_collisions=False
        cfg.robot.init_state.joint_pos={**{f"joint{i}":v for i,v in enumerate([0.,1.2,1.5,.3,0.,0.],1)},"panda_finger_joint.*":.039}
        cfg.robot.actuators={
            "arm":ImplicitActuatorCfg(joint_names_expr=["joint[1-6]"],effort_limit_sim=30.,velocity_limit_sim=5.,stiffness=400.,damping=40.),
            "gripper":ImplicitActuatorCfg(joint_names_expr=["panda_finger_joint.*"],effort_limit_sim=200.,velocity_limit_sim=.2,stiffness=2000.,damping=100.)
        }
        result.append(cfg)
    return tuple(result)
