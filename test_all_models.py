import os
import sys
import time
import csv
import cv2
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from models.blazepose_model import BlazePoseModel
from models.movenet_model import MoveNetModel
from models.openpose_model import OpenPoseLightweightModel

from config import MAX_FRAMES, CONFIDENCE_THRESHOLD


VIDEO_PATH = os.path.join(
    PROJECT_ROOT, "tests", "assets", "test_squat.mp4"
)

OUTPUT_DIR = os.path.join(
    PROJECT_ROOT, "tests", "output"
)

WARMUP_RUNS = 3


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


def warmup_model(model, video_path):
    """Предварительный прогрев модели."""

    cap = cv2.VideoCapture(video_path)

    try:
        ok, frame = cap.read()

        if not ok:
            raise RuntimeError(
                "Не удалось прочитать кадр для прогрева."
            )

        for _ in range(WARMUP_RUNS):
            model.detect(frame)

    finally:
        cap.release()


def benchmark_model(model, video_path, max_frames=MAX_FRAMES):
    """Измерение производительности модели."""

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        cap.release()
        raise RuntimeError(
            f"Не удалось открыть видео: {video_path}"
        )

    latencies = []
    detected_frames = 0
    total_frames = 0

    total_start = time.perf_counter()

    try:
        while total_frames < max_frames:

            ok, frame = cap.read()

            if not ok:
                break

            t0 = time.perf_counter()

            keypoints = model.detect(frame)

            latency_ms = (
                time.perf_counter() - t0
            ) * 1000

            latencies.append(latency_ms)

            if keypoints is not None:
                if np.any(
                    keypoints[:, 2] >= CONFIDENCE_THRESHOLD
                ):
                    detected_frames += 1

            total_frames += 1

        total_time = (
            time.perf_counter() - total_start
        )

    finally:
        cap.release()

    if total_frames != max_frames:
        raise RuntimeError(
            f"Обработано {total_frames} кадров "
            f"вместо {max_frames}."
        )

    avg_latency = float(np.mean(latencies))

    avg_fps = total_frames / total_time

    detection_rate = (
        detected_frames / total_frames * 100
    )

    return {
        "frames": total_frames,
        "detected": detected_frames,
        "detection_rate": round(detection_rate, 1),
        "avg_latency_ms": round(avg_latency, 2),
        "avg_fps": round(avg_fps, 2),
    }


def main():

    if not os.path.exists(VIDEO_PATH):
        raise FileNotFoundError(
            f"Не найдено видео: {VIDEO_PATH}"
        )

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    results = []

    for name, factory in MODEL_FACTORIES.items():

        print(f"\n{'=' * 50}")
        print(f"Модель: {name}")
        print(f"{'=' * 50}")

        model = factory()

        try:
            model.load()

            print("  Измерение производительности...")

            metrics = benchmark_model(
                model, VIDEO_PATH
            )

            metrics["model"] = name
            results.append(metrics)

            print(
                f"  Кадров: {metrics['frames']}"
            )

            print(
                f"  Детекция: {metrics['detected']} "
                f"({metrics['detection_rate']}%)"
            )

            print(
                f"  Latency: "
                f"{metrics['avg_latency_ms']} мс"
            )

            print(
                f"  FPS: {metrics['avg_fps']}"
            )

        finally:
            model.release()

    csv_path = os.path.join(
        OUTPUT_DIR, "results.csv"
    )

    with open(
        csv_path, "w", newline="", encoding="utf-8"
    ) as f:

        fieldnames = [
            "model",
            "frames",
            "detected",
            "detection_rate",
            "avg_latency_ms",
            "avg_fps"
        ]

        writer = csv.DictWriter(
            f, fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(results)

    print(f"\n{'=' * 50}")
    print(f"Результаты сохранены: {csv_path}")
    print(f"{'=' * 50}")

    print(
        f"\n{'Модель':<12} "
        f"{'FPS':>8} "
        f"{'Latency (мс)':>15} "
        f"{'Detection %':>13}"
    )

    print("-" * 52)

    for r in results:

        print(
            f"{r['model']:<12} "
            f"{r['avg_fps']:>8.2f} "
            f"{r['avg_latency_ms']:>15.2f} "
            f"{r['detection_rate']:>12.1f}%"
        )


if __name__ == "__main__":
    main()
