"""Общий алгоритм анализа приседаний для обоих интерфейсов."""

from collections import deque
from dataclasses import dataclass

import numpy as np

from analysis.angles import calculate_angle
from analysis.repetitions import RepetitionCounter
from config import (
    CONFIDENCE_THRESHOLD,
    JOINT_TRIPLET,
    KNEE_ANGLE_DOWN,
    KNEE_ANGLE_UP,
    MIN_FRAMES_IN_PHASE,
    SMOOTH_WINDOW,
)


@dataclass
class SquatResult:
    keypoints: np.ndarray | None
    angle: float
    repetitions: int
    feedback: str


class SquatAnalyzer:
    """Сглаживает точки COCO-17 и обновляет конечный автомат на каждом кадре."""

    def __init__(self):
        self.counter = RepetitionCounter(
            down_threshold=KNEE_ANGLE_DOWN,
            up_threshold=KNEE_ANGLE_UP,
            min_frames_in_phase=MIN_FRAMES_IN_PHASE,
        )
        self.smooth_buffer = {}

    def reset(self):
        self.smooth_buffer.clear()
        self.counter.reset()

    def _smooth(self, keypoints):
        if keypoints is None:
            self.smooth_buffer.clear()
            return None

        points = np.asarray(keypoints, dtype=float)
        if points.shape != (17, 3):
            raise ValueError("Ожидается массив ключевых точек COCO-17 (17, 3).")

        smoothed = np.zeros_like(points)
        for i, kp in enumerate(points):
            if np.all(np.isfinite(kp)) and kp[2] >= CONFIDENCE_THRESHOLD:
                buffer = self.smooth_buffer.setdefault(
                    i, deque(maxlen=SMOOTH_WINDOW)
                )
                buffer.append(kp.copy())
                smoothed[i] = np.mean(buffer, axis=0)
            else:
                # Недостоверные точки не рисуются и не участвуют в расчёте угла.
                self.smooth_buffer.pop(i, None)

        return smoothed

    def process(self, keypoints) -> SquatResult:
        smoothed = self._smooth(keypoints)
        angle = float("nan")

        if smoothed is not None:
            a, b, c = JOINT_TRIPLET
            if all(smoothed[i, 2] >= CONFIDENCE_THRESHOLD for i in (a, b, c)):
                angle = calculate_angle(smoothed[a], smoothed[b], smoothed[c])

        previous_reps = self.counter.count
        # В том числе на пропущенных кадрах: NaN сбрасывает подтверждение фазы.
        repetitions = self.counter.update(angle)

        if not np.isfinite(angle):
            feedback = "Суставы не определены"
        elif angle < 60:
            feedback = "Слишком глубоко!"
        elif repetitions > previous_reps:
            feedback = "Повторение выполнено!"
        elif self.counter.stage == "DOWN":
            feedback = "Поднимайтесь!"
        else:
            feedback = "Выполните приседание!"

        return SquatResult(smoothed, angle, repetitions, feedback)
