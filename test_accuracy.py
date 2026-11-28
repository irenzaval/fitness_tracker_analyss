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

from config import (
    MAX_FRAMES,
    CONFIDENCE_THRESHOLD,
    REFERENCE_MODEL,
    JOINT_TRIPLET
)


VIDEO_PATH = os.path.join(
    PROJECT_ROOT, "tests", "assets", "test_squat.mp4"
)

OUTPUT_DIR = os.path.join(
    PROJECT_ROOT, "tests", "output"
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


def collect_angles(model, video_path, max_frames=MAX_FRAMES):
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        cap.release()
        raise RuntimeError(
            f"Не удалось открыть видео: {video_path}"
        )

    angles = []
    a, b, c = JOINT_TRIPLET

    try:
        for frame_idx in range(max_frames):
            ok, frame = cap.read()

            if not ok:
                break

            keypoints = model.detect(frame)
            angle = float('nan')

            if keypoints is not None:
                if (
                    keypoints[a][2] >= CONFIDENCE_THRESHOLD
                    and keypoints[b][2] >= CONFIDENCE_THRESHOLD
                    and keypoints[c][2] >= CONFIDENCE_THRESHOLD
                ):
                    angle = calculate_angle(
                        keypoints[a],
                        keypoints[b],
                        keypoints[c]
                    )

            if not np.isfinite(angle):
                angle = float('nan')

            angles.append(angle)

    finally:
        cap.release()

    if len(angles) != max_frames:
        raise RuntimeError(
            f"Обработано {len(angles)} кадров "
            f"вместо {max_frames}."
        )

    return angles


def save_angles_csv(model_name, angles, output_dir):
    path = os.path.join(
        output_dir, f"angles_{model_name}.csv"
    )

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)

        writer.writerow(["frame", "angle_deg"])

        for i, angle in enumerate(angles):
            writer.writerow([
                i,
                round(float(angle), 3)
                if np.isfinite(angle) else ""
            ])

    return path


def main():
    if not os.path.exists(VIDEO_PATH):
        raise FileNotFoundError(
            f"Не найдено видео: {VIDEO_PATH}"
        )

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    all_angles = {}

    for name, factory in MODEL_FACTORIES.items():

        print(f"\n{'=' * 50}")
        print(f"Сбор углов: {name}")
        print(f"{'=' * 50}")

        model = factory()

        try:
            model.load()

            angles = collect_angles(
                model, VIDEO_PATH
            )

            all_angles[name] = angles

            valid = int(
                np.isfinite(angles).sum()
            )

            print(f"  Кадров: {len(angles)}")
            print(f"  Валидных углов: {valid}")

            path = save_angles_csv(
                name, angles, OUTPUT_DIR
            )

            print(f"  Сохранено: {path}")

        finally:
            model.release()

    ref_angles = np.asarray(
        all_angles[REFERENCE_MODEL],
        dtype=float
    )

    if not np.any(np.isfinite(ref_angles)):
        raise RuntimeError(
            "Референсная модель не определила "
            "ни одного достоверного угла."
        )

    results = []

    print(f"\n{'=' * 50}")
    print(f"Точность относительно {REFERENCE_MODEL}")
    print(f"{'=' * 50}")

    for name, angles in all_angles.items():

        angles = np.asarray(angles, dtype=float)

        m = mae(ref_angles, angles)
        r = rmse(ref_angles, angles)

        valid_pairs = int(np.sum(
            np.isfinite(ref_angles)
            & np.isfinite(angles)
        ))

        results.append({
            "model": name,
            "mae_deg": round(m, 3)
            if np.isfinite(m) else "n/a",
            "rmse_deg": round(r, 3)
            if np.isfinite(r) else "n/a",
            "valid_pairs": valid_pairs
        })

        if valid_pairs == 0:
            print(
                f"  {name:<12} "
                "MAE=n/a  RMSE=n/a "
                "(нет общих валидных кадров)"
            )

        else:
            reference_label = (
                " (референс)"
                if name == REFERENCE_MODEL
                else ""
            )

            print(
                f"  {name:<12} "
                f"MAE={m:.2f}°  "
                f"RMSE={r:.2f}°  "
                f"(пар: {valid_pairs})"
                f"{reference_label}"
            )

    results_path = os.path.join(
        OUTPUT_DIR, "accuracy_results.csv"
    )

    with open(
        results_path, "w", newline="", encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=[
                "model",
                "mae_deg",
                "rmse_deg",
                "valid_pairs"
            ]
        )

        writer.writeheader()
        writer.writerows(results)

    print(f"\nРезультаты сохранены: {results_path}")


if __name__ == "__main__":
    main()
