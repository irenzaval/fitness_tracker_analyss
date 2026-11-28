import os
import csv
import numpy as np
import matplotlib.pyplot as plt

from config import (
    MAX_FRAMES,
    KNEE_ANGLE_DOWN,
    KNEE_ANGLE_UP,
    OUTLIER_THRESHOLD_DEG
)


PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

OUTPUT_DIR = os.path.join(
    PROJECT_ROOT, "tests", "output"
)

PLOTS_DIR = os.path.join(
    OUTPUT_DIR, "plots"
)


MODELS = ["BlazePose", "MoveNet", "OpenPose"]

COLORS = {
    "BlazePose": "#1f77b4",
    "MoveNet": "#ff7f0e",
    "OpenPose": "#2ca02c",
}


def load_angles(csv_path):
    frames, angles = [], []

    with open(csv_path, encoding="utf-8") as f:

        reader = csv.DictReader(f)

        for row in reader:
            frames.append(int(row["frame"]))

            raw = row["angle_deg"]

            angle = (
                float(raw)
                if raw not in ("", None)
                else np.nan
            )

            angles.append(
                angle if np.isfinite(angle) else np.nan
            )

    frames = np.array(frames, dtype=int)
    angles = np.array(angles, dtype=float)

    if not np.array_equal(
        frames, np.arange(MAX_FRAMES)
    ):
        raise ValueError(
            f"Некорректная последовательность кадров: "
            f"{csv_path}"
        )

    return frames, angles


def outlier_rate(
    angles,
    threshold=OUTLIER_THRESHOLD_DEG
):
    outliers = 0
    valid_pairs = 0

    for i in range(1, len(angles)):

        if (
            np.isfinite(angles[i])
            and np.isfinite(angles[i - 1])
        ):

            valid_pairs += 1

            if abs(
                angles[i] - angles[i - 1]
            ) > threshold:

                outliers += 1

    if valid_pairs == 0:
        return float("nan"), 0

    return (
        outliers / valid_pairs * 100.0,
        valid_pairs
    )


def main():

    os.makedirs(PLOTS_DIR, exist_ok=True)

    data = {}

    for model in MODELS:

        path = os.path.join(
            OUTPUT_DIR, f"angles_{model}.csv"
        )

        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Не найден файл: {path}"
            )

        frames, angles = load_angles(path)

        data[model] = (frames, angles)

        valid_count = int(
            np.isfinite(angles).sum()
        )

        print(
            f"{model}: {len(frames)} кадров, "
            f"{valid_count} валидных"
        )

    fig, ax = plt.subplots(figsize=(12, 6))

    for model, (frames, angles) in data.items():

        ax.plot(
            frames,
            angles,
            label=model,
            color=COLORS[model],
            linewidth=1.8,
            alpha=0.9
        )

        valid = np.isfinite(angles)

        ax.scatter(
            frames[valid],
            angles[valid],
            s=12,
            color=COLORS[model],
            alpha=0.6
        )

    ax.set_xlabel(
        "Номер кадра", fontsize=12
    )

    ax.set_ylabel(
        "Угол колена, градусы", fontsize=12
    )

    ax.set_title(
        "Сравнение угла колена: "
        "BlazePose vs MoveNet vs OpenPose",
        fontsize=13
    )

    ax.axhline(
        KNEE_ANGLE_DOWN,
        color="gray",
        linestyle="--",
        linewidth=1,
        alpha=0.5
    )

    ax.axhline(
        KNEE_ANGLE_UP,
        color="gray",
        linestyle="--",
        linewidth=1,
        alpha=0.5
    )

    ax.text(
        0.5,
        KNEE_ANGLE_DOWN + 1,
        f"down_threshold ({KNEE_ANGLE_DOWN}°)",
        fontsize=8,
        color="gray"
    )

    ax.text(
        0.5,
        KNEE_ANGLE_UP + 1,
        f"up_threshold ({KNEE_ANGLE_UP}°)",
        fontsize=8,
        color="gray"
    )

    ax.legend(loc="best", fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 200)

    plot_path = os.path.join(
        PLOTS_DIR, "angles_comparison.png"
    )

    fig.tight_layout()
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)

    print(f"\nГрафик сохранён: {plot_path}")

    print(f"\n{'=' * 50}")

    print(
        f"Outlier rate "
        f"(порог {OUTLIER_THRESHOLD_DEG}°)"
    )

    print(f"{'=' * 50}")

    results = []

    for model, (frames, angles) in data.items():

        rate, pairs = outlier_rate(angles)

        results.append({
            "model": model,
            "outlier_rate_pct": round(rate, 2)
            if np.isfinite(rate) else "n/a",
            "valid_pairs": pairs,
        })

        if not np.isfinite(rate):

            print(
                f"  {model:<12} "
                "outlier_rate=n/a "
                "(нет валидных пар)"
            )

        else:

            print(
                f"  {model:<12} "
                f"outlier_rate={rate:.2f}% "
                f"(пар: {pairs})"
            )

    out_path = os.path.join(
        OUTPUT_DIR, "outlier_rates.csv"
    )

    with open(
        out_path, "w", newline="", encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=[
                "model",
                "outlier_rate_pct",
                "valid_pairs"
            ]
        )

        writer.writeheader()
        writer.writerows(results)

    print(f"\nOutlier rates сохранены: {out_path}")


if __name__ == "__main__":
    main()
