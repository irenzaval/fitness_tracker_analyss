import numpy as np


class RepetitionCounter:
    def __init__(
        self,
        down_threshold=90,
        up_threshold=160,
        min_frames_in_phase=3
    ):
        self.down_threshold = down_threshold
        self.up_threshold = up_threshold
        self.min_frames_in_phase = min_frames_in_phase

        self.stage = "UP"
        self.count = 0
        self.frames_in_phase = 0

    def update(self, angle):
        if angle is None or not np.isfinite(angle):
            self.frames_in_phase = 0
            return self.count

        if self.stage == "UP":
            condition = angle <= self.down_threshold
        else:
            condition = angle > self.up_threshold

        if condition:
            self.frames_in_phase += 1
        else:
            self.frames_in_phase = 0

        if self.frames_in_phase >= self.min_frames_in_phase:
            if self.stage == "UP":
                self.stage = "DOWN"
            else:
                self.stage = "UP"
                self.count += 1

            self.frames_in_phase = 0

        return self.count

    def reset(self):
        self.stage = "UP"
        self.count = 0
        self.frames_in_phase = 0
