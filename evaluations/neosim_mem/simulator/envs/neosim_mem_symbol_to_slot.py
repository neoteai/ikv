"""NeoSim-Mem: bind the semantic symbol BALL to one of three USB slots."""

from ._base_task import *
from .neosim_mem_hidden_usb_slot import (
    Task as HiddenUSBTask,
    TaskCfg as HiddenUSBTaskCfg,
    SLOT_NAMES,
    SLOT_HEIGHT,
    USB_TIP,
    HOLE_DEPTH,
    NEUTRAL_COLOR,
)
from .neosim_mem_utils import save_phase, set_actor_visible
import itertools
import numpy as np
from pxr import Gf


SYMBOL_NAMES = ("symbol_ball", "symbol_gear", "symbol_cup")
SYMBOL_ASSETS = ("BALL.usd", "GEAR.usd", "CUP.usd")
SYMBOL_COLORS = ((0.95, 0.08, 0.04), (0.08, 0.25, 0.95), (0.95, 0.75, 0.04))
SLOT_Y = (-0.085, 0.0, 0.085)
PERMUTATIONS = tuple(itertools.permutations(range(3)))
PRE_CUE_STEPS = 30
CUE_STEPS = 120


@configclass
class TaskCfg(HiddenUSBTaskCfg):
    step_lim = 1500


class Task(HiddenUSBTask):
    cue_end = PRE_CUE_STEPS + CUE_STEPS

    def set_cue(self, tick):
        if tick != self.cue_end:
            return False
        for name in SYMBOL_NAMES:
            set_actor_visible(self, name, False)
        return True

    def __init__(self, cfg, mode="collect", render_mode=None, **kwargs):
        # Initialize UIPC first; visual-only USDs must not alter mesh enumeration.
        super().__init__(cfg, mode, render_mode, **kwargs)
        self._spawn_visual_symbols()

    def create_actors(self):
        super().create_actors()

    def _spawn_visual_symbols(self):
        for i, (name, asset) in enumerate(zip(SYMBOL_NAMES, SYMBOL_ASSETS)):
            scale = (0.55, 0.55, 0.55) if asset == "CUP.usd" else (1.0, 1.0, 1.0)
            spawn = sim_utils.UsdFileCfg(
                usd_path=str(OBJECTS_ROOT / asset),
                scale=scale,
                rigid_props=RigidBodyPropertiesCfg(
                    kinematic_enabled=True,
                    disable_gravity=True,
                ),
            )
            spawn.func(
                f"/World/envs/env_0/{name}", spawn,
                translation=(0.46, SLOT_Y[i], 0.02),
                orientation=(1.0, 0.0, 0.0, 0.0),
            )

    def _reset_actors(self):
        super()._reset_actors()
        permutation = PERMUTATIONS[int(self.cfg.seed) % len(PERMUTATIONS)]
        # permutation[slot] is semantic id: 0 ball, 1 gear, 2 cup.
        self.symbol_by_slot = list(permutation)
        self.target_slot_idx = int(self.symbol_by_slot.index(0))
        for slot_idx, symbol_idx in enumerate(self.symbol_by_slot):
            z = 0.014 if symbol_idx != 2 else 0.030
            name = SYMBOL_NAMES[symbol_idx]
            prim = self.scene.stage.GetPrimAtPath(f"/World/envs/env_0/{name}")
            prim.GetAttribute("xformOp:translate").Set(Gf.Vec3d(0.46, SLOT_Y[slot_idx], z))
            set_actor_visible(self, name, True)
        self.metadata.update(
            {
                "memory_task": "symbol_to_slot_binding",
                "query_symbol": "ball",
                "symbol_by_slot": [SYMBOL_NAMES[i].replace("symbol_", "") for i in self.symbol_by_slot],
                "target_slot_idx": self.target_slot_idx,
                "binding_permutation_id": int(self.cfg.seed) % len(PERMUTATIONS),
                "cue_seconds": CUE_STEPS * self.cfg.sim.dt,
            }
        )

    def _play_once(self):
        save_phase(self, PRE_CUE_STEPS, "memory_pre_cue")
        self.metadata["cue_start_step"] = int(self.step_count)
        save_phase(self, CUE_STEPS, "memory_binding_cue")
        for name in SYMBOL_NAMES:
            set_actor_visible(self, name, False)
        self.metadata["cue_end_step"] = int(self.step_count)
        save_phase(self, self.memory_delay_steps, "memory_delay")
        self.metadata["query_start_step"] = int(self.step_count)

        self.move(
            self.atom.place_actor(
                self.usb, target_pose=self.hole_pose, pre_dis=0.02, dis=0.004, is_open=False
            ),
            tag="query_align_bound_slot", time_dilation_factor=0.5,
        )
        self.move(
            self.atom.move_by_displacement(z=HOLE_DEPTH * 0.9, xyz_coord="local"),
            tag="query_insert_1", time_dilation_factor=0.5,
            constraint_pose=[1, 1, 1, 1, 1, 0],
        )
        self.move(
            self.atom.move_by_displacement(z=HOLE_DEPTH * 0.6, xyz_coord="local"),
            tag="query_insert_2", time_dilation_factor=0.5,
            constraint_pose=[1, 1, 1, 1, 1, 0],
        )
        self.delay(20, is_save=True)
