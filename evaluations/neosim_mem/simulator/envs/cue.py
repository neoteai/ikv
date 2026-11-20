"""Drive memory cues from simulator ticks during closed-loop policy rollouts."""


class TimedCue:
    def reset(self, *args, **kwargs):
        self._cue_origin = None
        result = super().reset(*args, **kwargs)
        if self.mode == "eval":
            self._cue_origin = self.step_count
            self.set_cue(0)
            self._update_render()
        return result

    def _step(self, *args, **kwargs):
        result = super()._step(*args, **kwargs)
        origin = getattr(self, "_cue_origin", None)
        if origin is not None and self.set_cue(self.step_count - origin):
            self._update_render()
        return result

    def query_open(self):
        origin = getattr(self, "_cue_origin", None)
        return origin is None or self.step_count - origin >= self.cue_end + self.memory_delay_steps
