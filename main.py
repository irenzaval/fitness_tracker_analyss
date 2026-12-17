import cv2
import time
from collections import deque

from models.blazepose_model import BlazePoseModel
from models.movenet_model import MoveNetModel
from models.openpose_model import OpenPoseLightweightModel
from analysis.squat_analyzer import SquatAnalyzer
from ui.opencv_ui import OpenCVUI

from config import CONFIDENCE_THRESHOLD, VIDEO_WIDTH, VIDEO_HEIGHT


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
    model = MODEL_FACTORIES[model_name]()
    cap = None

    try:
        print(f"Загрузка {model_name}...")
        model.load()

        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            raise RuntimeError("Не удалось открыть веб-камеру.")

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, VIDEO_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, VIDEO_HEIGHT)

        analyzer = SquatAnalyzer()
        ui = OpenCVUI(
            frame_width=VIDEO_WIDTH,
            frame_height=VIDEO_HEIGHT
        )
        frame_times = deque(maxlen=FPS_WINDOW)

        print("Управление: M - сменить модель, Q - выход")

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            result = analyzer.process(model.detect(frame))

            if result.keypoints is not None:
                frame = model.draw_skeleton(frame, result.keypoints)

            frame_times.append(time.perf_counter())
            elapsed = frame_times[-1] - frame_times[0]
            fps = (len(frame_times) - 1) / elapsed if elapsed > 0 else 0.0

            frame = ui.draw_interface(
                frame, result.repetitions, result.angle, fps, result.feedback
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

            cv2.imshow("Fitness Tracker Pro", frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break

            elif key == ord("m"):
                print("Переключение модели...")

                model.release()
                analyzer.reset()
                frame_times.clear()

                current_model_idx = (current_model_idx + 1) % len(MODEL_NAMES)
                model_name = MODEL_NAMES[current_model_idx]

                if model_name == "OpenPose":
                    print("ВНИМАНИЕ: OpenPose на CPU работает медленно.")

                print(f"Загрузка {model_name}...")
                model = MODEL_FACTORIES[model_name]()
                model.load()
                print(f"Загружена модель: {model_name}")

    finally:
        if cap is not None:
            cap.release()
        try:
            cv2.destroyAllWindows()
        finally:
            model.release()


if __name__ == "__main__":
    main()
