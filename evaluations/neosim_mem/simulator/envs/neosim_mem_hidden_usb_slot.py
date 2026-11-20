"""NeoSim-Mem task: remember a briefly highlighted USB slot and insert into it.

This task intentionally reuses only existing NeoSim assets.  Three identical
USBSlot instances are placed on the table.  During the recorded part of the
episode, the target slot is highlighted, all slots return to an identical
neutral appearance, a configurable memory delay follows, and the scripted
expert inserts the already-grasped USB into the remembered target.

The policy never receives target_slot_idx; it is stored only in episode
metadata for supervision and automatic scoring.
"""

from ._base_task import *
from .cue import TimedCue
import numpy as np
import torch


SLOT_HEIGHT = 0.013
HOLE_DEPTH = 0.011
USB_TIP = 0.0315
BODY_CENTER = 0.0055
GRIP_Z = -BODY_CENTER

SLOT_X = 0.55
SLOT_Y = (-0.085, 0.0, 0.085)
SLOT_NAMES = tuple(f"slot_{i}" for i in range(3))

NEUTRAL_COLOR = (0.18, 0.18, 0.18)
CUE_COLOR = (1.0, 0.10, 0.02)
PRE_CUE_STEPS = 30
CUE_STEPS = 120
# 120 Hz: 1, 1.5, 2, 3, 5, 8, and 10 seconds.
MEMORY_DELAY_CHOICES = (120, 180, 240, 360, 600, 960, 1200)
# Groups 0..8 were already collected with the original three-delay policy.
# Preserve them so an interrupted 210-episode run can resume at seed 25.
LEGACY_DELAY_GROUPS = (120, 180, 120, 240, 120, 240, 120, 120, 120)
_remaining_delays = np.array(
    [120] * 4 + [180] * 9 + [240] * 8
    + [360] * 10 + [600] * 10 + [960] * 10 + [1200] * 10,
    dtype=np.int64,
)
np.random.default_rng(20_260_923).shuffle(_remaining_delays)
BALANCED_DELAY_GROUPS = LEGACY_DELAY_GROUPS + tuple(
    int(v) for v in _remaining_delays
)
assert len(BALANCED_DELAY_GROUPS) == 70
assert all(BALANCED_DELAY_GROUPS.count(v) == 10 for v in MEMORY_DELAY_CHOICES)
OBSERVATION_X_RANGE = (0.43, 0.48)
OBSERVATION_Y_RANGE = (-0.055, 0.055)
OBSERVATION_Z_RANGE = (0.14, 0.18)


@configclass
class TaskCfg(BaseTaskCfg):
    cameras = [
        CameraCfg(
            name="head",
            prim_path="/World/envs/env_.*/Camera",
            # Same view family as insert_USB, pulled back slightly in x so all
            # three y-separated slots remain visible in the memory cue.
            offset=CameraCfg.OffsetCfg(
                pos=(0.76, 0.0, 0.075),
                rot=(0.512, 0.512, 0.487, 0.487),
                convention="opengl",
            ),
            data_types=["rgb", "depth"],
            spawn=sim_utils.PinholeCameraCfg(
                focal_length=2.5,
                focus_distance=1.0,
                horizontal_aperture=4.2,
                clipping_range=(0.1, 100.0),
            ),
            width=480,
            height=270,
            update_period=1 / 120,
        ),
        CameraCfg(
            name="wrist",
            prim_path="/World/envs/env_.*/Robot/WristCamera/Camera",
            data_types=["rgb", "depth"],
            spawn=None,
            width=480,
            height=270,
            update_period=1 / 120,
        ),
    ]
    step_lim = 2300
    max_save_frames = 1400


class Task(TimedCue, BaseTask):
    cue_end = PRE_CUE_STEPS + CUE_STEPS

    def set_cue(self, tick):
        if tick == PRE_CUE_STEPS:
            self.slots[self.target_slot_idx].set_color(CUE_COLOR, name="MemCue")
        elif tick == self.cue_end:
            self._set_all_slot_colors(NEUTRAL_COLOR, "MemNeutralAfterCue")
        else:
            return False
        return True

    def __init__(
        self,
        cfg: BaseTaskCfg,
        mode: Literal["collect", "eval"] = "collect",
        render_mode: str | None = None,
        **kwargs,
    ):
        cfg.sim.physics_material.dynamic_friction = 2.5
        cfg.sim.physics_material.static_friction = 2.5
        cfg.uipc_sim.contact.default_friction_ratio = 2.5
        self.planner_ignore_actors = {"usb"}
        self.slots = []
        self.target_slot_idx = 0
        self.observation_pose = None
        self.memory_delay_steps = MEMORY_DELAY_CHOICES[0]
        self.hole_pose = None
        super().__init__(cfg, mode, render_mode, **kwargs)

    def create_actors(self):
        self.slots = []
        for i, y in enumerate(SLOT_Y):
            slot = self._actor_manager.add_from_usd_file(
                name=SLOT_NAMES[i],
                asset_path="USBSlot.usd",
                pose=Pose([SLOT_X, y, 0.002], [1, 0, 0, 0]),
                density=1e5,
            )
            self.slots.append(slot)
        self.usb = self._actor_manager.add_from_usd_file(
            name="usb",
            asset_path="USB.usd",
            pose=Pose([0.45, 0.0, 0.25], [1, 0, 0, 0]),
        )

    def _set_all_slot_colors(self, color, material_name):
        for slot in self.slots:
            slot.set_color(color, name=material_name)

    def _reset_actors(self):
        # Cycle targets by seed for exact class balance on every contiguous
        # three-seed block. Layout jitter remains random but seed-reproducible.
        self.target_slot_idx = int(self.cfg.seed % len(self.slots))
        # Seeds in each three-episode target block share the same independently
        # generated observation pose and delay. Thus robot pose cannot reveal
        # which slot is the target, while both still vary across the dataset.
        memory_rng = np.random.default_rng(
            100_000 + int(self.cfg.seed // len(self.slots))
        )
        self.observation_pose = Pose(
            [
                float(memory_rng.uniform(*OBSERVATION_X_RANGE)),
                float(memory_rng.uniform(*OBSERVATION_Y_RANGE)),
                float(memory_rng.uniform(*OBSERVATION_Z_RANGE)),
            ],
            [1, 0, 0, 0],
        )
        group_idx = int(self.cfg.seed // len(self.slots))
        self.memory_delay_steps = (
            BALANCED_DELAY_GROUPS[group_idx]
            if group_idx < len(BALANCED_DELAY_GROUPS)
            else int(memory_rng.choice(MEMORY_DELAY_CHOICES))
        )
        slot_positions = []
        for i, slot in enumerate(self.slots):
            jitter = self.create_noise([0.003, 0.003, 0.0])
            pose = Pose([SLOT_X, SLOT_Y[i], slot.get_pose()[2]], [1, 0, 0, 0]).add_offset(jitter)
            slot.set_pose(pose)
            slot_positions.append([float(v) for v in pose.p])
        self._set_all_slot_colors(NEUTRAL_COLOR, "MemNeutral")

        gc = self._robot_manager.get_gripper_center_pose()
        self.usb.set_pose(Pose(gc.p, [1, 0, 0, 0]).add_bias([0.0, 0.0, GRIP_Z]))
        n, dev = self.num_envs, self.device
        self._robot_manager.set_gripper(
            torch.full((n, 2), 0.006, device=dev), force=True
        )
        self._robot_manager.set_gripper(
            torch.zeros((n, 2), device=dev), force=False
        )

        self.metadata.update(
            {
                "benchmark": "neosim_mem_v1",
                "memory_task": "hidden_usb_slot",
                "target_slot_idx": self.target_slot_idx,
                "target_assignment": "seed_mod_num_slots",
                "slot_positions": slot_positions,
                "observation_pose": self.observation_pose.tolist(),
                "observation_pose_group": int(self.cfg.seed // len(self.slots)),
                "observation_pose_target_independent": True,
                "pre_cue_steps": PRE_CUE_STEPS,
                "pre_cue_seconds": PRE_CUE_STEPS * self.cfg.sim.dt,
                "cue_steps": CUE_STEPS,
                "cue_seconds": CUE_STEPS * self.cfg.sim.dt,
                "memory_delay_steps": self.memory_delay_steps,
                "memory_delay_seconds": self.memory_delay_steps * self.cfg.sim.dt,
                "memory_delay_choices": list(MEMORY_DELAY_CHOICES),
                "memory_delay_schedule": "balanced_210_v2",
                "cue_color": list(CUE_COLOR),
                "neutral_color": list(NEUTRAL_COLOR),
            }
        )

    def pre_move(self):
        self.delay(10)
        self.move(self.atom.close_gripper())
        # Compute the query target, but do not move above it before the cue.
        # The recorded observation starts at a random target-independent pose.
        target_slot = self.slots[self.target_slot_idx]
        self.hole_pose = target_slot.get_pose().add_bias(
            [0.0, 0.0, SLOT_HEIGHT + USB_TIP]
        )
        self.move(
            self.atom.place_actor(
                self.usb,
                target_pose=self.observation_pose,
                pre_dis=0.05,
                dis=0.02,
                is_open=False,
            )
        )

    def _save_memory_phase(self, steps, tag):
        """Advance a recorded memory phase without replacing its phase tag."""
        for _ in range(steps):
            self.atom_tag = tag
            self._step(is_save=True)

    def _play_once(self):
        # Reveal/encode phase. These frames are part of the saved trajectory.
        self._save_memory_phase(PRE_CUE_STEPS, "memory_pre_cue")
        self.slots[self.target_slot_idx].set_color(CUE_COLOR, name="MemCue")
        self.metadata["cue_start_step"] = int(self.step_count)
        self._save_memory_phase(CUE_STEPS, "memory_cue")

        # Hide phase: the target becomes visually identical to both distractors.
        self._set_all_slot_colors(NEUTRAL_COLOR, "MemNeutralAfterCue")
        self.metadata["cue_end_step"] = int(self.step_count)
        self._save_memory_phase(self.memory_delay_steps, "memory_delay")
        self.metadata["query_start_step"] = int(self.step_count)

        # Query/manipulation phase, reusing the validated insert_USB motion.
        self.move(
            self.atom.place_actor(
                self.usb,
                target_pose=self.hole_pose,
                pre_dis=0.02,
                dis=0.004,
                is_open=False,
            ),
            tag="query_align_target",
            time_dilation_factor=0.5,
        )
        self.move(
            self.atom.move_by_displacement(z=HOLE_DEPTH * 0.9, xyz_coord="local"),
            tag="query_insert_1",
            time_dilation_factor=0.5,
            constraint_pose=[1, 1, 1, 1, 1, 0],
        )
        self.move(
            self.atom.move_by_displacement(z=HOLE_DEPTH * 0.6, xyz_coord="local"),
            tag="query_insert_2",
            time_dilation_factor=0.5,
            constraint_pose=[1, 1, 1, 1, 1, 0],
        )
        self.delay(20, is_save=True)

    def check_success(self, z_threshold=-0.008):
        if not self.query_open():
            return False
        rels = [
            self.usb.get_pose().rebase(
                slot.get_pose().add_bias([0.0, 0.0, SLOT_HEIGHT + USB_TIP])
            )
            for slot in self.slots
        ]
        inserted = [
            bool(
                np.all(np.abs(rel.p[0:2]) < np.array([0.005, 0.005]))
                and rel.p[2] < z_threshold
                and np.dot(
                    rel.to_transformation_matrix()[:3, 2], np.array([0, 0, 1])
                ) > 0.95
            )
            for rel in rels
        ]
        selected = inserted.index(True) if sum(inserted) == 1 else -1
        target_rel = rels[self.target_slot_idx]
        self.metadata.update(
            {
                'selected_slot_idx': int(selected),
                'memory_correct': bool(selected == self.target_slot_idx),
                'inserted_by_slot': inserted,
                'target_rel_pose': target_rel.tolist(),
            }
        )
        return selected == self.target_slot_idx
