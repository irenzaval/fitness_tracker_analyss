"""Отображение последнего достоверного угла при короткой потере точек."""

import math


class AngleDisplay:
    def __init__(self, max_missing_frames=3):
        self.max_missing_frames = max_missing_frames
        self.last_valid_angle = None
        self.missing_frames = 0

    def update(self, angle):
        if angle is not None and math.isfinite(angle):
            self.last_valid_angle = angle
            self.missing_frames = 0
            return "Угол колена", f"{int(angle)}°"

        self.missing_frames += 1
        if (self.last_valid_angle is not None
                and self.missing_frames <= self.max_missing_frames):
            return "Последний угол колена", f"{int(self.last_valid_angle)}°"
        return "Угол колена", "—"
