from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


ROOT = Path(__file__).resolve().parents[1]

METRICS_DIR = ROOT / "results" / "metrics"
FIGURES_DIR = ROOT / "results" / "figures"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")

COLORS = {
    "python": "#3776AB",
    "cpp": "#00599C"
}

LABELS = {
    "python": "Python",
    "cpp": "C++"
}


def save_figure(name):
    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / name,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


def plot_metric(
    summary, metric, title, ylabel,
    filename, multiplier=1
):
    fig, axes = plt.subplots(
        1, 2, figsize=(10, 5)
    )

    for ax, mode in zip(
        axes, ["sample", "full"]
    ):
        selected = summary[
            (summary["mode"] == mode)
            & (summary["metric"] == metric)
        ]

        selected = selected.set_index("language")

        languages = ["python", "cpp"]

        means = [
            selected.loc[lang, "mean"] * multiplier
            for lang in languages
        ]

        errors = [
            selected.loc[lang, "std"] * multiplier
            for lang in languages
        ]

        bars = ax.bar(
            [LABELS[lang] for lang in languages],
            means,
            yerr=errors,
            capsize=5,
            color=[COLORS[lang] for lang in languages],
            alpha=0.85
        )

        ax.bar_label(
            bars,
            fmt="%.2f",
            padding=8
        )

        ax.set_title(
            f"{mode.capitalize()} dataset"
        )

        ax.set_ylabel(ylabel)

        ax.set_ylim(
            0,
            max(
                mean + error
                for mean, error in zip(means, errors)
            ) * 1.2
        )

    fig.suptitle(title)

    save_figure(filename)


def plot_training_variability(raw):
    fig, axes = plt.subplots(
        1, 2, figsize=(11, 5)
    )

    for ax, mode in zip(
        axes, ["sample", "full"]
    ):
        selected = raw[raw["mode"] == mode]

        for language in ["python", "cpp"]:
            group = selected[
                selected["language"] == language
            ].sort_values("repeat")

            ax.plot(
                group["repeat"],
                group["training_seconds"],
                marker="o",
                linewidth=2,
                label=LABELS[language],
                color=COLORS[language]
            )

        ax.set_title(
            f"{mode.capitalize()} dataset"
        )

        ax.set_xlabel("Repeat")
        ax.set_ylabel("Training time (seconds)")
        ax.set_xticks(range(1, 6))
        ax.legend()

    fig.suptitle("Training Time Across Repeated Runs")

    save_figure(
        "benchmark_training_variability.png"
    )


def compare_languages(summary):
    results = []

    metrics = [
        "loading_seconds",
        "training_seconds",
        "prediction_seconds",
        "peak_memory_mib",
        "peak_increase_mib",
        "training_throughput",
        "prediction_throughput"
    ]

    for mode in ["sample", "full"]:
        for metric in metrics:
            selected = summary[
                (summary["mode"] == mode)
                & (summary["metric"] == metric)
            ].set_index("language")

            python_mean = selected.loc[
                "python", "mean"
            ]

            cpp_mean = selected.loc[
                "cpp", "mean"
            ]

            python_median = selected.loc[
                "python", "median"
            ]

            cpp_median = selected.loc[
                "cpp", "median"
            ]

            results.append({
                "mode": mode,
                "metric": metric,
                "python_mean": python_mean,
                "cpp_mean": cpp_mean,
                "python_median": python_median,
                "cpp_median": cpp_median,
                "cpp_mean_change_percent": (
                    (cpp_mean - python_mean)
                    / python_mean * 100
                ),
                "cpp_median_change_percent": (
                    (cpp_median - python_median)
                    / python_median * 100
                )
            })

    comparison = pd.DataFrame(results)

    comparison.to_csv(
        METRICS_DIR / "benchmark_language_comparison.csv",
        index=False
    )

    return comparison


def count_lines(path):
    lines = path.read_text(
        encoding="utf-8"
    ).splitlines()

    return {
        "total_lines": len(lines),
        "nonempty_lines": sum(
            bool(line.strip())
            for line in lines
        )
    }


def compare_code_size():
    groups = {
        "python": [
            ROOT / "python" / "logistic_regression.py"
        ],
        "cpp": [
            ROOT / "cpp" / "include"
            / "logistic_regression.hpp",

            ROOT / "cpp" / "src"
            / "logistic_regression.cpp"
        ]
    }

    records = []

    for language, paths in groups.items():
        for path in paths:
            counts = count_lines(path)

            records.append({
                "language": language,
                "file": path.relative_to(ROOT).as_posix(),
                **counts
            })

    details = pd.DataFrame(records)

    details.to_csv(
        METRICS_DIR / "development_code_size_details.csv",
        index=False
    )

    totals = details.groupby(
        "language",
        as_index=False
    )[["total_lines", "nonempty_lines"]].sum()

    totals.to_csv(
        METRICS_DIR / "development_code_size_summary.csv",
        index=False
    )

    totals = totals.set_index("language")

    languages = ["python", "cpp"]

    values = [
        totals.loc[lang, "nonempty_lines"]
        for lang in languages
    ]

    plt.figure(figsize=(7, 5))

    bars = plt.bar(
        [LABELS[lang] for lang in languages],
        values,
        color=[COLORS[lang] for lang in languages]
    )

    plt.bar_label(bars, padding=5)

    plt.ylabel("Non-empty source lines")

    plt.title(
        "Core Logistic Regression Source Code Size"
    )

    plt.ylim(0, max(values) * 1.2)

    save_figure(
        "benchmark_code_size.png"
    )

    return totals


def main():
    raw = pd.read_csv(
        METRICS_DIR / "benchmark_raw_results.csv"
    )

    summary = pd.read_csv(
        METRICS_DIR / "benchmark_summary.csv"
    )

    verification = pd.read_csv(
        METRICS_DIR / "benchmark_verification.csv"
    )

    if len(raw) != 20:
        raise ValueError("Expected 20 benchmark runs")

    if len(verification) != 10:
        raise ValueError("Expected 10 comparisons")

    if not (
        verification["different_predictions"] == 0
    ).all():
        raise ValueError("Different predictions detected")

    counts = raw.groupby(
        ["mode", "language"]
    ).size()

    if len(counts) != 4 or not (counts == 5).all():
        raise ValueError("Invalid experiment groups")

    print("Benchmark input verification: PASSED")

    plot_metric(
        summary,
        "training_seconds",
        "Training Time Comparison",
        "Seconds",
        "benchmark_training_time.png"
    )

    plot_metric(
        summary,
        "prediction_seconds",
        "Prediction Time Comparison",
        "Milliseconds",
        "benchmark_prediction_time.png",
        multiplier=1000
    )

    plot_metric(
        summary,
        "peak_memory_mib",
        "Peak Memory Comparison",
        "Memory (MiB)",
        "benchmark_peak_memory.png"
    )

    plot_metric(
        summary,
        "training_throughput",
        "Training Throughput Comparison",
        "Sample visits per second",
        "benchmark_training_throughput.png"
    )

    plot_training_variability(raw)

    comparison = compare_languages(summary)

    code_size = compare_code_size()

    print("\nLanguage comparison:")

    selected = comparison[
        comparison["metric"].isin([
            "training_seconds",
            "prediction_seconds",
            "peak_memory_mib"
        ])
    ]

    print(selected.to_string(index=False))

    print("\nCore source code size:")

    print(code_size.to_string())

    print("\nMaximum numerical differences:")

    for column in [
        "weights_max_difference",
        "history_max_difference",
        "probabilities_max_difference"
    ]:
        print(
            f"{column}: "
            f"{verification[column].max():.12e}"
        )

    print(
        "Different predictions:",
        verification["different_predictions"].sum()
    )

    print("\nAll benchmark analyses completed")


if __name__ == "__main__":
    main()