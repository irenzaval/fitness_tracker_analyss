import os
import csv
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "tests", "output")

RESULTS_CSV = os.path.join(OUTPUT_DIR, "results.csv")
ACCURACY_CSV = os.path.join(OUTPUT_DIR, "accuracy_results.csv")
OUTLIER_CSV = os.path.join(OUTPUT_DIR, "outlier_rates.csv")
FINAL_CSV = os.path.join(OUTPUT_DIR, "final_score.csv")

WEIGHTS = {
    "accuracy": 0.30,
    "speed": 0.25,
    "latency": 0.20,
    "resources": 0.15,
    "robustness": 0.10,
}

MEMORY_MB = {
    "BlazePose": 50,
    "MoveNet": 10,
    "OpenPose": 500,
}


def read_csv(filename):
    if not os.path.exists(filename):
        print(f"ВНИМАНИЕ: файл не найден: {filename}")
        return []
    with open(filename, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def normalize(values, higher_is_better=True):
    vals = np.array(values, dtype=float)
    vmin, vmax = vals.min(), vals.max()
    if vmax - vmin < 1e-9:
        return np.ones_like(vals)

    if higher_is_better:
        return (vals - vmin) / (vmax - vmin)
    else:
        return 1.0 - (vals - vmin) / (vmax - vmin)


def main():
    print("=" * 60)
    print("РАСЧЕТ СВОДНОЙ ОЦЕНКИ МОДЕЛЕЙ")
    print("=" * 60)

    data = {}

    for row in read_csv(RESULTS_CSV):
        name = row["model"]
        if name not in data: data[name] = {}
        data[name]["speed"] = float(row["avg_fps"])
        data[name]["latency"] = float(row["avg_latency_ms"])

    # MAE
    for row in read_csv(ACCURACY_CSV):
        name = row["model"]
        if name not in data: data[name] = {}
        mae_val = row["mae_deg"]
        data[name]["accuracy"] = float(mae_val) if mae_val != "n/a" else 999.0

    for row in read_csv(OUTLIER_CSV):
        name = row["model"]
        if name not in data: data[name] = {}
        rate_val = row["outlier_rate_pct"]
        data[name]["robustness"] = float(rate_val) if rate_val != "n/a" else 100.0

    for name in data:
        data[name]["resources"] = MEMORY_MB.get(name, 100)

    models = list(data.keys())
    if not models:
        print("Нет данных для расчета.")
        return

    normalized = {model: {} for model in models}

    for criterion in WEIGHTS:
        values = [data[m][criterion] for m in models]

        higher_is_better = criterion in ("speed",)

        norm_vals = normalize(values, higher_is_better)

        for i, model in enumerate(models):
            normalized[model][criterion] = norm_vals[i]

    final_scores = {}
    for model in models:
        score = sum(
            WEIGHTS[crit] * normalized[model][crit]
            for crit in WEIGHTS
        )
        final_scores[model] = score

    print(
        f"\n{'Модель':<12} {'MAE (°)':>8} {'FPS':>8} {'Lat (мс)':>10} {'Mem (МБ)':>10} {'Outlier %':>10} | {'Оценка S':>8}")
    print("-" * 80)

    sorted_models = sorted(models, key=lambda m: final_scores[m], reverse=True)

    for model in sorted_models:
        d = data[model]
        print(f"{model:<12} {d['accuracy']:>8.2f} {d['speed']:>8.2f} "
              f"{d['latency']:>10.2f} {d['resources']:>10.0f} "
              f"{d['robustness']:>10.2f} | {final_scores[model]:>8.3f}")

    with open(FINAL_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "mae_deg", "fps", "latency_ms", "memory_mb", "outlier_pct", "score_S"])
        for model in sorted_models:
            d = data[model]
            writer.writerow([
                model,
                round(d["accuracy"], 2),
                round(d["speed"], 2),
                round(d["latency"], 2),
                d["resources"],
                round(d["robustness"], 2),
                round(final_scores[model], 3)
            ])

    print(f"\nРезультаты сохранены: {FINAL_CSV}")
    print(f"Лучшая модель: {sorted_models[0]} (S = {final_scores[sorted_models[0]]:.3f})")


if __name__ == "__main__":
    main()