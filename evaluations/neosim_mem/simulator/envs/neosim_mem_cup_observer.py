"""Score model rollouts from measured poses and gripper states, not expert flags."""
import numpy as np

class MultiCupObserver:
    def __init__(self, starts, handover, place, target):
        self.starts = np.asarray(starts)
        self.handover = np.asarray(handover)
        self.place = np.asarray(place)
        self.target = int(target)
        self.first_selected = None
        self.probed = np.zeros(3, dtype=bool)
        self.returned = np.zeros(3, dtype=bool)
        self.holds = np.zeros(3, dtype=int)
        self.placed = np.zeros(3, dtype=int)
        self.transferred = np.zeros(3, dtype=bool)

    def step(self, cup_xyz, upright, grip_a, grip_b, ee_b):
        xyz = np.asarray(cup_xyz)
        displacement = np.linalg.norm(xyz[:, :2] - self.starts[:, :2], axis=1)
        lifted_from_start = (xyz[:, 2] >= self.starts[:, 2] + .035) & (displacement < .035)
        if self.returned.all() and self.first_selected is None and grip_a < .90:
            candidates = np.flatnonzero(lifted_from_start)
            if len(candidates) == 1:
                self.first_selected = int(candidates[0])
        self.probed |= lifted_from_start
        self.returned |= self.probed & (displacement < .025) & (abs(xyz[:, 2] - self.starts[:, 2]) < .015) & (grip_a > .90)
        hold = (self.returned.all() & (xyz[:, 2] > .085) &
                (np.linalg.norm(xyz[:, :2] - self.handover[:2], axis=1) < .025) &
                (grip_a > .90) & (grip_b < .90) &
                (np.linalg.norm(xyz - np.asarray(ee_b), axis=1) < .15))
        self.holds = np.where(hold, self.holds + 1, 0)
        self.transferred |= self.holds >= 15
        on_plate = (np.linalg.norm(xyz[:, :2] - self.place[:2], axis=1) < .035) & (abs(xyz[:, 2] - self.place[2]) < .025) & (np.asarray(upright) > .9) & (grip_b > .90)
        self.placed = np.where(on_plate, self.placed + 1, 0)
        return bool(self.transferred[self.target] and self.placed[self.target] >= 15)
