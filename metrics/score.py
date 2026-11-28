import os
import csv
import numpy as np

from config import WEIGHTS


PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

OUTPUT_DIR = os.path.join(PROJECT_ROOT, "tests", "output")

RESULTS_CSV = os.path.join(OUTPUT_DIR, "results.csv")
ACCURACY_CSV = os.path.join(OUTPUT_DIR, "accuracy_results.csv")
OUTLIER_CSV = os.path.join(OUTPUT_DIR, "outlier_rates.csv")
FINAL_CSV = os.path.join(OUTPUT_DIR, "final_score.csv")


MEMORY_MB = {
    "BlazePose": 50,
    "MoveNet": 10,
    "OpenPose": 500,
}



def read_csv(filename):
    if not os.path.exists(filename):
        raise FileNotFoundError(
            f"Файл не найден: {filename}"
        )

    with open(filename, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def parse_value(value, model, criterion):
    try:
        result = float(value)
    except (ValueError, TypeError):
        raise ValueError(
            f"{model}: отсутствует значение {criterion}"
        )

    if not np.isfinite(result):
        raise ValueError(
            f"{model}: некорректное значение {criterion}"
        )

    return result


def normalize(values, higher_is_better=True):
    vals = np.array(values, dtype=float)

    if not np.all(np.isfinite(vals)):
        raise ValueError(
            "Нормализация содержит некорректные данные."
        )

    vmin, vmax = vals.min(), vals.max()

    if vmax - vmin < 1e-9:
        return np.ones_like(vals)

    if higher_is_better:
        return (vals - vmin) / (vmax - vmin)

    return (vmax - vals) / (vmax - vmin)


def main():
    print("=" * 60)
    print("РАСЧЕТ СВОДНОЙ ОЦЕНКИ МОДЕЛЕЙ")
    print("=" * 60)

    data = {}

    for row in read_csv(RESULTS_CSV):
        name = row["model"]

        data.setdefault(name, {})

        data[name]["fps"] = parse_value(
            row["avg_fps"], name, "FPS"
        )

        data[name]["latency"] = parse_value(
            row["avg_latency_ms"], name, "Latency"
        )

    for row in read_csv(ACCURACY_CSV):
        name = row["model"]

        data.setdefault(name, {})

        data[name]["accuracy"] = parse_value(
            row["mae_deg"], name, "MAE"
        )

    for row in read_csv(OUTLIER_CSV):
        name = row["model"]

        data.setdefault(name, {})

        data[name]["robustness"] = parse_value(
            row["outlier_rate_pct"], name, "Outlier Rate"
        )

    for name in data:
        if name not in MEMORY_MB:
            raise ValueError(
                f"Неизвестная модель: {name}"
            )

        data[name]["resources"] = MEMORY_MB[name]

    models = list(data.keys())

    if not models:
        print("Нет данных для расчета.")
        return

    if set(models) != set(MEMORY_MB):
        raise ValueError(
            "Для сравнения необходимы данные всех трех моделей."
        )

    for model in models:
        for criterion in WEIGHTS:
            if criterion not in data[model]:
                raise ValueError(
                    f"{model}: отсутствует критерий {criterion}"
                )

    normalized = {model: {} for model in models}

    for criterion in WEIGHTS:
        values = [data[m][criterion] for m in models]

        higher_is_better = criterion == "fps"

        norm_vals = normalize(
            values, higher_is_better
        )

        for i, model in enumerate(models):
            normalized[model][criterion] = norm_vals[i]

    final_scores = {}

    for model in models:
        score = sum(
            WEIGHTS[crit] * normalized[model][crit]
            for crit in WEIGHTS
        )

        final_scores[model] = float(score)

    sorted_models = sorted(
        models,
        key=lambda m: final_scores[m],
        reverse=True
    )

    print(
        f"\n{'Модель':<12} "
        f"{'MAE (°)':>8} "
        f"{'FPS':>8} "
        f"{'Lat (мс)':>10} "
        f"{'Mem (МБ)':>10} "
        f"{'Outlier %':>10} | "
        f"{'Оценка S':>8}"
    )

    print("-" * 80)

    for model in sorted_models:
        d = data[model]

        print(
            f"{model:<12} "
            f"{d['accuracy']:>8.2f} "
            f"{d['fps']:>8.2f} "
            f"{d['latency']:>10.2f} "
            f"{d['resources']:>10.0f} "
            f"{d['robustness']:>10.2f} | "
            f"{final_scores[model]:>8.3f}"
        )

    print("\nНОРМАЛИЗОВАННЫЕ ПОКАЗАТЕЛИ")

    print(
        f"{'Модель':<12} "
        f"{'Accuracy':>10} "
        f"{'FPS':>10} "
        f"{'Latency':>10} "
        f"{'Resources':>10} "
        f"{'Robustness':>10}"
    )

    for model in sorted_models:
        n = normalized[model]

        print(
            f"{model:<12} "
            f"{n['accuracy']:>10.3f} "
            f"{n['fps']:>10.3f} "
            f"{n['latency']:>10.3f} "
            f"{n['resources']:>10.3f} "
            f"{n['robustness']:>10.3f}"
        )

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    with open(
        FINAL_CSV, "w", newline="", encoding="utf-8"
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "model",
            "mae_deg",
            "fps",
            "latency_ms",
            "memory_mb",
            "outlier_pct",
            "score_S"
        ])

        for model in sorted_models:
            d = data[model]

            writer.writerow([
                model,
                round(d["accuracy"], 2),
                round(d["fps"], 2),
                round(d["latency"], 2),
                d["resources"],
                round(d["robustness"], 2),
                round(final_scores[model], 3)
            ])

    print(f"\nРезультаты сохранены: {FINAL_CSV}")

    print(
        f"Лучшая модель по сводной оценке: "
        f"{sorted_models[0]} "
        f"(S = {final_scores[sorted_models[0]]:.3f})"
    )


if __name__ == "__main__":
    main()
