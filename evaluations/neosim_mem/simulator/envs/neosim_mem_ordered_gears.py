"""NeoSim-Mem: remember a demonstrated gear order and assemble in that order."""

from ._base_task import *
from .cue import TimedCue
from .dual_gear_holder import (
    Task as GearTask,
    TaskCfg as GearTaskCfg,
)
from .neosim_mem_utils import save_phase, choose_memory_delay
import itertools


ORDERS = tuple(itertools.permutations(range(3)))
GEAR_COLORS = ((0.90, 0.12, 0.08), (0.08, 0.30, 0.90), (0.95, 0.78, 0.06))
CUE_ITEM_STEPS = 60
HIGHLIGHT = (1.0, 0.12, 0.02)


@configclass
class TaskCfg(GearTaskCfg):
    step_lim = 2300
    max_save_frames = 2400


class Task(TimedCue, GearTask):
    cue_end = 3 * CUE_ITEM_STEPS

    def set_cue(self, tick):
        if tick < self.cue_end and tick % CUE_ITEM_STEPS == 0:
            active = self.target_order[tick // CUE_ITEM_STEPS]
            for idx, gear in enumerate(self.gears):
                gear.set_color(HIGHLIGHT if idx == active else (0.18, 0.18, 0.18), name=f"OrderCue{idx}")
        elif tick == self.cue_end:
            for idx, gear in enumerate(self.gears):
                gear.set_color(GEAR_COLORS[idx], name=f"GearColorAfterCue{idx}")
        else:
            return False
        return True

    def _reset_actors(self):
        super()._reset_actors()
        self.target_order = list(ORDERS[int(self.cfg.seed) % len(ORDERS)])
        self.executed_order = []
        self.memory_delay_steps = choose_memory_delay(int(self.cfg.seed), len(ORDERS))
        self.metadata.update(
            {
                "benchmark": "neosim_mem_v1",
                "memory_task": "ordered_gears",
                "target_order": list(self.target_order),
                "order_names": [f"gear_{i}" for i in self.target_order],
                "cue_item_seconds": CUE_ITEM_STEPS * self.cfg.sim.dt,
                "memory_delay_seconds": self.memory_delay_steps * self.cfg.sim.dt,
            }
        )

    def _play_once(self):
        self.metadata["cue_start_step"] = int(self.step_count)
        for gear_idx in self.target_order:
            for i, gear in enumerate(self.gears):
                gear.set_color(HIGHLIGHT if i == gear_idx else (0.18, 0.18, 0.18), name=f"OrderCue{i}")
            save_phase(self, CUE_ITEM_STEPS, f"memory_order_cue_{gear_idx}")
        for i, gear in enumerate(self.gears):
            gear.set_color(GEAR_COLORS[i], name=f"GearColorAfterCue{i}")
        self.metadata["cue_end_step"] = int(self.step_count)
        save_phase(self, self.memory_delay_steps, "memory_delay")
        self.metadata["query_start_step"] = int(self.step_count)

        targets = self._target_poses()
        for step_idx, gear_idx in enumerate(self.target_order):
            # The y=-0.20 gear belongs to B's reachable workspace in every order.
            if gear_idx != 1:
                rm, atom, arm = self._robot_manager, self.atom_a, "a"
            else:
                rm, atom, arm = self._robot_manager_b, self.atom_b, "b"
            if not self._top_grasp(self.gears[gear_idx], rm, atom, arm, camera_up=(1, 0, 0)):
                return False
            if not self._place_on_peg(
                self.gears[gear_idx], rm, atom, arm, targets[gear_idx],
                f"order_{step_idx}_gear_{gear_idx}",
            ):
                return False
            self.executed_order.append(int(gear_idx))
        self.delay(10, is_save=True)

    def check_success(self):
        if not self.query_open():
            return False
        if self.mode == "eval":
            for index, (gear, target) in enumerate(zip(self.gears, self._settled_poses())):
                if index in self.executed_order:
                    continue
                pose = gear.get_pose()
                radial = np.linalg.norm(np.asarray(pose.p[:2]) - target.p[:2])
                upright = pose.to_transformation_matrix()[2, 2]
                arm = self._robot_manager_b if index == 1 else self._robot_manager
                if (radial < .012 and abs(pose.p[2] - target.p[2]) < .018
                        and upright > .75 and arm.get_gripper_percentage() > .9):
                    self.executed_order.append(index)
        physical = bool(super().check_success())
        prefix = 0
        for actual, target in zip(self.executed_order, self.target_order):
            if actual != target:
                break
            prefix += 1
        order_ok = self.executed_order == self.target_order
        self.metadata.update(
            {
                "executed_order": list(self.executed_order),
                "longest_correct_prefix": int(prefix),
                "order_correct": bool(order_ok),
                "memory_correct": bool(order_ok),
                "physical_success": physical,
            }
        )
        return bool(physical and order_ok)
