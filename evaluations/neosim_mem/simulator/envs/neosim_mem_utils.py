"""Shared helpers for NeoSim-Mem delayed-query tasks."""

from pxr import UsdGeom
import numpy as np


MEMORY_DELAY_CHOICES = (120, 180, 240)


def set_actor_visible(task, actor_name, visible):
    prim = task.scene.stage.GetPrimAtPath(f"/World/envs/env_0/{actor_name}")
    if not prim.IsValid():
        return
    imageable = UsdGeom.Imageable(prim)
    if visible:
        imageable.MakeVisible()
    else:
        imageable.MakeInvisible()


def save_phase(task, steps, tag):
    for _ in range(int(steps)):
        task.atom_tag = tag
        task._step(is_save=True)


def grouped_memory_rng(seed, group_size):
    """Target variants in one group share pose/delay, preventing target leakage."""
    return np.random.default_rng(200_000 + int(seed // group_size))


def choose_memory_delay(seed, group_size):
    rng = grouped_memory_rng(seed, group_size)
    return int(rng.choice(MEMORY_DELAY_CHOICES))
