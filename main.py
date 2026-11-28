import cv2
import time
import numpy as np
from collections import deque

from models.blazepose_model import BlazePoseModel
from models.movenet_model import MoveNetModel
from models.openpose_model import OpenPoseLightweightModel
from analysis.angles import calculate_angle
from analysis.repetitions import RepetitionCounter
from ui.opencv_ui import OpenCVUI

from config import (
    CONFIDENCE_THRESHOLD,
    KNEE_ANGLE_DOWN,
    KNEE_ANGLE_UP,
    MIN_FRAMES_IN_PHASE,
    SMOOTH_WINDOW,
    VIDEO_WIDTH,
    VIDEO_HEIGHT,
    JOINT_TRIPLET
)


MODEL_FACTORIES = {
    "BlazePose": lambda: BlazePoseModel(
        conf_threshold=CONFIDENCE_THRESHOLD
    ),
    "MoveNet": lambda: MoveNetModel(
        conf_threshold=CONFIDENCE_THRESHOLD
    ),
    "OpenPose": lambda: OpenPoseLightweightModel(
        conf_threshold=CONFIDENCE_THRESHOLD
    ),
}

MODEL_NAMES = list(MODEL_FACTORIES.keys())

FPS_WINDOW = 30


def main():
    current_model_idx = 0
    model_name = MODEL_NAMES[current_model_idx]

    print(f"Загрузка {model_name}...")
    model = MODEL_FACTORIES[model_name]()
    model.load()

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, VIDEO_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, VIDEO_HEIGHT)

    counter = RepetitionCounter(
        down_threshold=KNEE_ANGLE_DOWN,
        up_threshold=KNEE_ANGLE_UP,
        min_frames_in_phase=MIN_FRAMES_IN_PHASE
    )

    ui = OpenCVUI(
        frame_width=VIDEO_WIDTH,
        frame_height=VIDEO_HEIGHT
    )

    frame_times = deque(maxlen=FPS_WINDOW)
    smooth_buffer = {}

    print("Управление: M - сменить модель, Q - выход")

    while cap.isOpened():
        ret, frame = cap.read()

        if not ret:
            break

        frame = cv2.flip(frame, 1)
        keypoints = model.detect(frame)

        if keypoints is not None:
            smoothed = np.zeros_like(keypoints)

            for i, kp in enumerate(keypoints):
                if (
                    kp[2] >= CONFIDENCE_THRESHOLD
                    and np.all(np.isfinite(kp))
                ):
                    smooth_buffer.setdefault(
                        i, deque(maxlen=SMOOTH_WINDOW)
                    ).append(kp)

                    smoothed[i] = np.mean(
                        smooth_buffer[i], axis=0
                    )
                else:
                    smooth_buffer.pop(i, None)
                    smoothed[i] = kp

            keypoints = smoothed

        else:
            smooth_buffer.clear()

        current_angle = float('nan')
        feedback_text = ""
        previous_reps = counter.count

        if keypoints is not None:
            frame = model.draw_skeleton(frame, keypoints)

            a, b, c = JOINT_TRIPLET

            if (
                keypoints[a][2] >= CONFIDENCE_THRESHOLD
                and keypoints[b][2] >= CONFIDENCE_THRESHOLD
                and keypoints[c][2] >= CONFIDENCE_THRESHOLD
            ):
                current_angle = calculate_angle(
                    keypoints[a],
                    keypoints[b],
                    keypoints[c]
                )

        reps = counter.update(current_angle)

        if np.isfinite(current_angle):
            if current_angle < 60:
                feedback_text = "Слишком глубоко!"

            elif reps > previous_reps:
                feedback_text = "Повторение выполнено!"

            elif counter.stage == "DOWN":
                feedback_text = "Поднимайтесь!"

            else:
                feedback_text = "Выполните приседание!"

        else:
            feedback_text = "Суставы не определены"

        frame_times.append(time.perf_counter())

        if len(frame_times) >= 2:
            fps = (
                (len(frame_times) - 1)
                / (frame_times[-1] - frame_times[0])
            )
        else:
            fps = 0.0

        frame = ui.draw_interface(
            frame,
            reps,
            current_angle,
            fps,
            feedback_text
        )

        cv2.putText(
            frame,
            f"Model: {model_name}",
            (20, frame.shape[0] - 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2
        )

        cv2.imshow('Fitness Tracker Pro', frame)

        key = cv2.waitKey(1) & 0xFF

        if key in (ord('q'), 27):
            break

        elif key == ord('m'):
            print("Переключение модели...")

            model.release()
            smooth_buffer.clear()
            frame_times.clear()

            current_model_idx = (
                (current_model_idx + 1) % len(MODEL_NAMES)
            )

            model_name = MODEL_NAMES[current_model_idx]

            if model_name == "OpenPose":
                print(
                    "ВНИМАНИЕ: OpenPose на CPU работает "
                    "~0.7 FPS, это может занять время"
                )

            print(f"Загрузка {model_name}...")

            model = MODEL_FACTORIES[model_name]()
            model.load()

            counter.reset()

            print(f"Загружена модель: {model_name}")

    cap.release()
    cv2.destroyAllWindows()
    model.release()


if __name__ == '__main__':
    main()
