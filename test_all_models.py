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


VIDEO_PATH = os.path.join(PROJECT_ROOT, "tests", "assets", "test_squat.mp4")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "tests", "output")
MAX_FRAMES = 60
CONF_THRESHOLD = 0.2

MODEL_FACTORIES = {
    "BlazePose": lambda: BlazePoseModel(conf_threshold=CONF_THRESHOLD),
    "MoveNet":   lambda: MoveNetModel(conf_threshold=CONF_THRESHOLD),
    "OpenPose":  lambda: OpenPoseLightweightModel(conf_threshold=CONF_THRESHOLD),
}


def benchmark_model(model, video_path, max_frames=MAX_FRAMES):
    """Прогоняет видео через модель, возвращает метрики."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Не удалось открыть видео: {video_path}")

    latencies = []
    detected_frames = 0
    total_frames = 0

    while total_frames < max_frames:
        ok, frame = cap.read()
        if not ok:
            break

        t0 = time.perf_counter()
        keypoints = model.detect(frame)
        latency_ms = (time.perf_counter() - t0) * 1000
        latencies.append(latency_ms)

        if keypoints is not None:
            detected_frames += 1

        total_frames += 1

    cap.release()

    avg_latency = float(np.mean(latencies)) if latencies else 0.0
    avg_fps = 1000.0 / avg_latency if avg_latency > 0 else 0.0
    detection_rate = detected_frames / max(total_frames, 1) * 100

    return {
        "frames": total_frames,
        "detected": detected_frames,
        "detection_rate": round(detection_rate, 1),
        "avg_latency_ms": round(avg_latency, 2),
        "avg_fps": round(avg_fps, 2),
    }


def main():
    if not os.path.exists(VIDEO_PATH):
        print(f"ОШИБКА: нет видео {VIDEO_PATH}")
        return

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    results = []

    for name, factory in MODEL_FACTORIES.items():
        print(f"\n{'=' * 50}")
        print(f"Модель: {name}")
        print(f"{'=' * 50}")

        try:
            model = factory()
            model.load()
            metrics = benchmark_model(model, VIDEO_PATH)
            metrics["model"] = name
            results.append(metrics)

            print(f"  Кадров: {metrics['frames']}")
            print(f"  Детекция: {metrics['detected']} ({metrics['detection_rate']}%)")
            print(f"  Latency: {metrics['avg_latency_ms']} мс")
            print(f"  FPS: {metrics['avg_fps']}")

            model.release()
        except Exception as e:
            print(f"  ОШИБКА: {type(e).__name__}: {e}")
            results.append({
                "model": name, "frames": 0, "detected": 0,
                "detection_rate": 0.0, "avg_latency_ms": 0.0, "avg_fps": 0.0,
                "error": str(e),
            })

    csv_path = os.path.join(OUTPUT_DIR, "results.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        fieldnames = ["model", "frames", "detected", "detection_rate",
                      "avg_latency_ms", "avg_fps"]
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)

    print(f"\n{'=' * 50}")
    print(f"Результаты сохранены: {csv_path}")
    print(f"{'=' * 50}")

    print(f"\n{'Модель':<12} {'FPS':>8} {'Latency (мс)':>15} {'Detection %':>13}")
    print("-" * 52)
    for r in results:
        print(f"{r['model']:<12} {r['avg_fps']:>8.2f} {r['avg_latency_ms']:>15.2f} {r['detection_rate']:>12.1f}%")


if __name__ == "__main__":
    main()