"""NeoSim-Mem: palpate three visually identical chips, remember and lift the softest."""

from ._base_task import *
from .grasp_chip import TaskCfg as GraspChipTaskCfg, CHIP_REST_Z, CHIP_QUAT, GRASP_Z
from .neosim_mem_utils import save_phase, choose_memory_delay
import os
import itertools
import numpy as np


CHIP_Y = (-0.105, 0.0, 0.105)
CHIP_X = 0.50
STIFFNESS = (1.0, 2.0, 4.0)
PERMUTATIONS = tuple(itertools.permutations(STIFFNESS))
PROBE_CLOSE = 0.20
PROBE_HOLD_STEPS = 20
QUERY_GRIP_DEPTH = 20.0  # mm; tighter final query grip to prevent thin-chip slip during lift
LIFT = 0.18  # higher final lift margin after intermittent physical lift misses
QUERY_CLOSE_HOLD_STEPS = 10  # let tactile contact settle before the final lift


@configclass
class TaskCfg(GraspChipTaskCfg):
    step_lim = 2600
    max_save_frames = 2000
    use_adaptive_grasp = True


class Task(BaseTask):
    def __init__(self, cfg, mode="collect", render_mode=None, **kwargs):
        cfg.sim.physics_material.dynamic_friction = 2.5
        cfg.sim.physics_material.static_friction = 2.5
        cfg.uipc_sim.contact.default_friction_ratio = 2.5
        cfg.use_adaptive_grasp = True
        self.planner_ignore_actors = {"chip_0", "chip_1", "chip_2"}
        super().__init__(cfg, mode, render_mode, **kwargs)
        self._robot_manager.ignore_actors = set(self.planner_ignore_actors)

    def create_actors(self):
        self.creation_seed = int(os.environ.get("NEOSIM_CHIP_CREATION_SEED", self.cfg.seed))
        self.creation_stiffness = list(PERMUTATIONS[self.creation_seed % len(PERMUTATIONS)])
        self.chips = []
        for i, y in enumerate(CHIP_Y):
            chip = self._actor_manager.add_from_usd_file(
                name=f"chip_{i}", asset_path="CHIP.usd",
                pose=Pose([CHIP_X, y, CHIP_REST_Z], CHIP_QUAT),
                constitution_cfg=UipcObjectCfg.StableNeoHookeanCfg(youngs_modulus=self.creation_stiffness[i]),
                density=1e3,
            )
            self.chips.append(chip)

    def _reset_actors(self):
        self.stiffness_by_slot = list(PERMUTATIONS[int(self.cfg.seed) % len(PERMUTATIONS)])
        # Assign material at creation; deformable reset teleport is unreliable.
        if self.stiffness_by_slot != self.creation_stiffness:
            raise RuntimeError("Chip permutation requires a fresh process with NEOSIM_CHIP_CREATION_SEED")
        self.slot_to_chip = list(range(3))
        for chip_idx, chip in enumerate(self.chips):
            chip.set_color((0.55, 0.55, 0.55), name=f"IdenticalChip{chip_idx}")
        self.target_slot_idx = int(np.argmin(self.stiffness_by_slot))
        self.target_chip_idx = int(self.slot_to_chip[self.target_slot_idx])
        self.memory_delay_steps = choose_memory_delay(int(self.cfg.seed), len(PERMUTATIONS))
        self.probe_pressure_mm = []
        self.metadata.update(
            {
                "benchmark": "neosim_mem_v1",
                "memory_task": "tactile_chip_selection",
                "query_property": "softest",
                "stiffness_by_slot": list(self.stiffness_by_slot),
                "target_slot_idx": self.target_slot_idx,
                "material_permutation_id": int(self.cfg.seed) % len(PERMUTATIONS),
                "memory_delay_seconds": self.memory_delay_steps * self.cfg.sim.dt,
            }
        )

    def _pressure(self):
        return float(self.cfg.robot.tactile_far_plane - torch.min(self._tactile_manager.get_min_depth()).item())

    def _probe_chip(self, slot):
        chip = self.chips[self.slot_to_chip[slot]]
        self.move(self.atom.open_gripper(1.0), tag=f"probe_{slot}_open")
        target = chip.get_pose().add_bias([0.0, 0.0, GRASP_Z])
        mat = target.to_transformation_matrix()
        cpose = construct_grasp_pose(target.p, mat[:3, 2], mat[:3, 1])
        cid = chip.register_point(cpose, type="contact")
        self.move(
            self.atom.grasp_actor(chip, contact_point_id=cid, pre_dis=0.05, is_close=False),
            tag=f"probe_{slot}_approach",
        )
        self.move(
            self.atom.close_gripper(PROBE_CLOSE, depth_threshold=None),
            tag=f"probe_{slot}_fixed_compression",
        )
        save_phase(self, PROBE_HOLD_STEPS, f"tactile_probe_{slot}")
        self.probe_pressure_mm.append(self._pressure())
        self.move(self.atom.open_gripper(1.0), tag=f"probe_{slot}_release")
        self.move(
            self.atom.move_by_displacement(z=0.07, xyz_coord="world"),
            tag=f"probe_{slot}_retreat",
        )

    def pre_move(self):
        self.delay(15)
        poses = [chip.get_pose().p.tolist() for chip in self.chips]
        if any(abs(p[1] - CHIP_Y[i]) > 0.025 for i, p in enumerate(poses)):
            raise RuntimeError(f"Physical chip slots incorrect: {poses}")
        self.metadata["physical_slot_version"] = 2
        self.metadata["initial_chip_positions"] = poses

    def _play_once(self):
        self.metadata["probe_start_step"] = int(self.step_count)
        for slot in range(3):
            self._probe_chip(slot)
        self.metadata["probe_end_step"] = int(self.step_count)
        self.move(self.atom.back_to_origin(), tag="return_home")
        save_phase(self, self.memory_delay_steps, "memory_delay")
        self.metadata["query_start_step"] = int(self.step_count)

        if len(self.probe_pressure_mm) != 3 or not np.isfinite(self.probe_pressure_mm).all():
            raise RuntimeError("Missing finite tactile measurements for all three chips")
        self.probe_selected_slot_idx = int(np.argmin(self.probe_pressure_mm))
        self.metadata["selection_source"] = "historical_tactile_probe_pressure"
        self.metadata["query_grip_depth_threshold_mm"] = QUERY_GRIP_DEPTH
        self.metadata["query_lift_m"] = LIFT
        self.metadata["query_close_hold_steps"] = QUERY_CLOSE_HOLD_STEPS
        chip = self.chips[self.slot_to_chip[self.probe_selected_slot_idx]]
        self.move(self.atom.open_gripper(1.0), tag="query_open")
        target = chip.get_pose().add_bias([0.0, 0.0, GRASP_Z])
        mat = target.to_transformation_matrix()
        cpose = construct_grasp_pose(target.p, mat[:3, 2], mat[:3, 1])
        cid = chip.register_point(cpose, type="contact")
        self.move(self.atom.grasp_actor(chip, contact_point_id=cid, is_close=False), tag="query_grasp")
        self.move(self.atom.close_gripper(depth_threshold=QUERY_GRIP_DEPTH), tag="query_close")
        save_phase(self, QUERY_CLOSE_HOLD_STEPS, "query_close_hold")
        self.move(
            self.atom.move_by_displacement(z=LIFT / 2, xyz_coord="world"),
            tag="query_lift_softest_1", constraint_pose=[1, 1, 1, 1, 1, 0],
        )
        self.move(
            self.atom.move_by_displacement(z=LIFT / 2, xyz_coord="world"),
            tag="query_lift_softest_2", constraint_pose=[1, 1, 1, 1, 1, 0],
        )
        self.delay(20, is_save=True)

    def check_success(self):
        zs = [float(chip.get_pose().p[2]) for chip in self.chips]
        lift_threshold = CHIP_REST_Z + 0.06
        lifted_candidates = [i for i, z in enumerate(zs) if z > lift_threshold]
        selected_chip = max(lifted_candidates, key=lambda i: zs[i]) if lifted_candidates else None
        if self.mode == "eval":
            return selected_chip == self.target_chip_idx and len(lifted_candidates) == 1
        selected_slot = int(np.argmin([abs(self.chips[selected_chip].get_pose().p[1] - y) for y in CHIP_Y])) if selected_chip is not None else None
        physical_slot_correct = selected_chip == selected_slot == self.target_slot_idx
        correct = selected_slot == self.target_slot_idx
        probe_inferred_slot = int(np.argmin(self.probe_pressure_mm)) if len(self.probe_pressure_mm) == 3 else None
        self.metadata.update(
            {
                "probe_pressure_mm": list(self.probe_pressure_mm),
                "selected_slot_idx": selected_slot,
                "selected_chip_idx": selected_chip,
                "memory_correct": bool(correct),
                "expert_query_chip_idx": int(self.slot_to_chip[self.probe_selected_slot_idx]),
                "expert_query_uses_ground_truth": False,
                "probe_inferred_slot_idx": probe_inferred_slot,
                "probe_signal_correct": probe_inferred_slot == self.target_slot_idx,
                "physical_pick_success": selected_chip is not None,
                "physical_slot_correct": bool(physical_slot_correct),
                "chip_z": zs,
            }
        )
        return bool(correct and physical_slot_correct and probe_inferred_slot == self.target_slot_idx)
