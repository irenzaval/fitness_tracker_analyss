import os
import sys
import csv
import cv2
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from models.blazepose_model import BlazePoseModel
from models.movenet_model import MoveNetModel
from models.openpose_model import OpenPoseLightweightModel
from analysis.angles import calculate_angle
from metrics.accuracy import mae, rmse


VIDEO_PATH = os.path.join(PROJECT_ROOT, "tests", "assets", "test_squat.mp4")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "tests", "output")
MAX_FRAMES = 60
CONF_THRESHOLD = 0.3
REFERENCE_MODEL = "OpenPose"

JOINT_TRIPLET = (11, 13, 15)

MODEL_FACTORIES = {
    "BlazePose": lambda: BlazePoseModel(conf_threshold=CONF_THRESHOLD),
    "MoveNet":   lambda: MoveNetModel(conf_threshold=CONF_THRESHOLD),
    "OpenPose":  lambda: OpenPoseLightweightModel(conf_threshold=CONF_THRESHOLD),
}


def collect_angles(model, video_path, max_frames=MAX_FRAMES):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Не удалось открыть видео: {video_path}")

    angles = []
    frame_idx = 0

    while frame_idx < max_frames:
        ok, frame = cap.read()
        if not ok:
            break

        keypoints = model.detect(frame)

        if keypoints is None:
            angles.append(float('nan'))
        else:
            a, b, c = JOINT_TRIPLET
            if (keypoints[a][2] >= CONF_THRESHOLD and
                keypoints[b][2] >= CONF_THRESHOLD and
                keypoints[c][2] >= CONF_THRESHOLD):
                angle = calculate_angle(keypoints[a], keypoints[b], keypoints[c])
                angles.append(angle)
            else:
                angles.append(float('nan'))

        frame_idx += 1

    cap.release()
    return angles


def save_angles_csv(model_name, angles, output_dir):
    path = os.path.join(output_dir, f"angles_{model_name}.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["frame", "angle_deg"])
        for i, a in enumerate(angles):
            writer.writerow([i, "" if np.isnan(a) else round(float(a), 3)])
    return path


def main():
    if not os.path.exists(VIDEO_PATH):
        print(f"ОШИБКА: нет видео {VIDEO_PATH}")
        return

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    all_angles = {}

    for name, factory in MODEL_FACTORIES.items():
        print(f"\n{'=' * 50}")
        print(f"Сбор углов: {name}")
        print(f"{'=' * 50}")

        try:
            model = factory()
            model.load()
            angles = collect_angles(model, VIDEO_PATH)
            model.release()

            all_angles[name] = angles
            valid = sum(1 for a in angles if not np.isnan(a))
            print(f"  Кадров: {len(angles)}, валидных углов: {valid}")

            path = save_angles_csv(name, angles, OUTPUT_DIR)
            print(f"  Сохранено: {path}")

        except Exception as e:
            print(f"  ОШИБКА: {type(e).__name__}: {e}")
            all_angles[name] = None

    if REFERENCE_MODEL not in all_angles or all_angles[REFERENCE_MODEL] is None:
        print(f"\nОШИБКА: эталонная модель {REFERENCE_MODEL} не отработала")
        return

    ref_angles = all_angles[REFERENCE_MODEL]
    results = []

    print(f"\n{'=' * 50}")
    print(f"Точность относительно {REFERENCE_MODEL}")
    print(f"{'=' * 50}")

    for name, angles in all_angles.items():
        if angles is None:
            results.append({
                "model": name, "mae_deg": "n/a", "rmse_deg": "n/a",
                "valid_pairs": 0
            })
            continue

        if name == REFERENCE_MODEL:
            results.append({
                "model": name, "mae_deg": 0.0, "rmse_deg": 0.0,
                "valid_pairs": sum(1 for a in angles if not np.isnan(a))
            })
            print(f"  {name:<12} MAE=0.00° (эталон)  RMSE=0.00°")
            continue

        m = mae(ref_angles, angles)
        r = rmse(ref_angles, angles)
        valid_pairs = sum(
            1 for a, b in zip(ref_angles, angles)
            if not np.isnan(a) and not np.isnan(b)
        )

        results.append({
            "model": name,
            "mae_deg": round(m, 3) if not np.isnan(m) else "n/a",
            "rmse_deg": round(r, 3) if not np.isnan(r) else "n/a",
            "valid_pairs": valid_pairs
        })

        if np.isnan(m):
            print(f"  {name:<12} MAE=n/a  RMSE=n/a  (нет общих валидных кадров)")
        else:
            print(f"  {name:<12} MAE={m:.2f}°  RMSE={r:.2f}°  (пар: {valid_pairs})")

    results_path = os.path.join(OUTPUT_DIR, "accuracy_results.csv")
    with open(results_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["model", "mae_deg", "rmse_deg", "valid_pairs"]
        )
        writer.writeheader()
        writer.writerows(results)

    print(f"\nРезультаты сохранены: {results_path}")


if __name__ == "__main__":
    main()