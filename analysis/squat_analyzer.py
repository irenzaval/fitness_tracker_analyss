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

LEG_TRIPLETS = {"left": JOINT_TRIPLET, "right": (12, 14, 16)}


@dataclass
class SquatResult:
    keypoints: np.ndarray | None
    angle: float
    repetitions: int
    feedback: str
    leg: str | None = None


class SquatAnalyzer:
    """Сглаживает точки COCO-17 и обновляет конечный автомат на каждом кадре."""

    def __init__(self, leg="left"):
        if leg not in ("left", "right", "auto"):
            raise ValueError("Неизвестный режим выбора ноги.")
        self.leg_mode = leg
        self.active_leg = None if leg == "auto" else leg
        self.alternate_frames = 0
        self.counter = RepetitionCounter(
            down_threshold=KNEE_ANGLE_DOWN,
            up_threshold=KNEE_ANGLE_UP,
            min_frames_in_phase=MIN_FRAMES_IN_PHASE,
        )
        self.smooth_buffer = {}

    def reset(self):
        self.smooth_buffer.clear()
        self.counter.reset()
        self.active_leg = None if self.leg_mode == "auto" else self.leg_mode
        self.alternate_frames = 0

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
        angles = {leg: float("nan") for leg in LEG_TRIPLETS}
        if smoothed is not None:
            for leg, (a, b, c) in LEG_TRIPLETS.items():
                if all(smoothed[i, 2] >= CONFIDENCE_THRESHOLD for i in (a, b, c)):
                    angles[leg] = calculate_angle(smoothed[a], smoothed[b], smoothed[c])

        switched = False
        if self.leg_mode == "auto":
            if self.active_leg is None:
                valid = [leg for leg, value in angles.items() if np.isfinite(value)]
                if valid:
                    # Начальная сторона выбирается по худшей уверенности трёх точек.
                    self.active_leg = max(valid, key=lambda leg: min(
                        keypoints[i][2] for i in LEG_TRIPLETS[leg]
                    ))
            else:
                alternate = "right" if self.active_leg == "left" else "left"
                if (not np.isfinite(angles[self.active_leg])
                        and np.isfinite(angles[alternate])):
                    self.alternate_frames += 1
                else:
                    self.alternate_frames = 0
                if self.alternate_frames >= MIN_FRAMES_IN_PHASE:
                    self.active_leg = alternate
                    self.alternate_frames = 0
                    # Не объединяем нижнюю фазу одной ноги с верхней другой.
                    # Завершённые раньше повторения сохраняются.
                    self.counter.stage = "UP"
                    self.counter.frames_in_phase = 0
                    switched = True

        angle = angles.get(self.active_leg, float("nan"))

        previous_reps = self.counter.count
        # В том числе на пропущенных кадрах: NaN сбрасывает подтверждение фазы.
        repetitions = self.counter.update(angle)

        if not np.isfinite(angle):
            feedback = "Суставы не определены"
        elif switched:
            feedback = "Выбрана другая нога для анализа"
        elif angle < 60:
            feedback = "Слишком глубоко!"
        elif repetitions > previous_reps:
            feedback = "Повторение выполнено!"
        elif self.counter.stage == "DOWN":
            feedback = "Поднимайтесь!"
        else:
            feedback = "Выполните приседание!"

        return SquatResult(smoothed, angle, repetitions, feedback, self.active_leg)
