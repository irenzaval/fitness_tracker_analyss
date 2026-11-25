import numpy as np


class RepetitionCounter:
    def __init__(self, down_threshold=90, up_threshold=165, min_frames_in_phase=3):
        self.down_threshold = down_threshold
        self.up_threshold = up_threshold
        self.min_frames_in_phase = min_frames_in_phase
        self.stage = "UP"
        self.count = 0
        self.frames_in_phase = 0

    def update(self, angle):
        if angle is None or np.isnan(angle):
            return self.count

        self.frames_in_phase += 1

        if angle < self.down_threshold and self.stage == "UP":
            if self.frames_in_phase >= self.min_frames_in_phase:
                self.stage = "DOWN"
                self.frames_in_phase = 0
        elif angle > self.up_threshold and self.stage == "DOWN":
            if self.frames_in_phase >= self.min_frames_in_phase:
                self.stage = "UP"
                self.count += 1
                self.frames_in_phase = 0

        return self.count

    def reset(self):
        self.stage = "UP"
        self.count = 0
        self.frames_in_phase = 0