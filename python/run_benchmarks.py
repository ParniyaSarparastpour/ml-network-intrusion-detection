from pathlib import Path
import subprocess
import sys
import time
import re
import json
import os
from datetime import datetime

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

BUILD_DIR = ROOT / "build"

CPP_DIR = ROOT / "data" / "processed" / "cpp"

METRICS_DIR = ROOT / "results" / "metrics"

REPEATS = 5
COOLDOWN = 10

FIELDS = {
    "Training samples": "training_samples",
    "Validation samples": "validation_samples",
    "Completed epochs": "epochs",
    "Parameter updates": "updates",
    "Best epoch": "best_epoch",
    "Best loss": "best_loss",
    "Accuracy": "accuracy",
    "Loading time": "loading_seconds",
    "Training time": "training_seconds",
    "Prediction time": "prediction_seconds",
    "Initial memory": "initial_memory_mib",
    "Initial peak": "initial_peak_mib",
    "Loaded memory": "loaded_memory_mib",
    "Loaded peak": "loaded_peak_mib",
    "Trained memory": "trained_memory_mib",
    "Trained peak": "trained_peak_mib",
    "Predicted memory": "predicted_memory_mib",
    "Peak memory": "peak_memory_mib",
    "Prediction throughput": "prediction_throughput"
}


def parse_output(output):
    result = {}

    for label, key in FIELDS.items():
        pattern = (
            r"^" + re.escape(label)
            + r":\s*([0-9.eE+-]+)"
        )

        match = re.search(
            pattern,
            output,
            re.MULTILINE
        )

        if match is None:
            raise ValueError(
                f"Missing benchmark field: {label}"
            )

        result[key] = float(match.group(1))

    if not np.isfinite(list(result.values())).all():
        raise ValueError("Invalid benchmark values")

    return result


def run_benchmark(language, mode, repeat, position, run_dir):
    print(
        f"\nRunning {language} | "
        f"{mode} | Repeat {repeat}/{REPEATS}",
        flush=True
    )

    env = os.environ.copy()

    env["OPENBLAS_NUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"

    if language == "python":
        command = [
            sys.executable,
            str(ROOT / "python" / "benchmark_shared.py"),
            mode
        ]

        working_dir = ROOT

        success_message = "Python benchmark PASSED"

    else:
        command = [
            str(BUILD_DIR / "benchmark_shared.exe"),
            mode
        ]

        working_dir = BUILD_DIR

        success_message = "C++ benchmark PASSED"

    start = time.perf_counter()

    completed = subprocess.run(
        command,
        cwd=working_dir,
        env=env,
        capture_output=True,
        text=True
    )

    process_time = time.perf_counter() - start

    log_path = run_dir / (
        f"{mode}_{repeat}_{language}.txt"
    )

    log_path.write_text(
        completed.stdout + "\n" + completed.stderr,
        encoding="utf-8"
    )

    print(completed.stdout)

    if completed.returncode != 0:
        raise RuntimeError(
            f"Benchmark failed. See {log_path}"
        )

    if success_message not in completed.stdout:
        raise RuntimeError(
            "Benchmark success message missing"
        )

    result = parse_output(completed.stdout)

    expected_samples = (
        100000 if mode == "sample" else 1207247
    )

    expected_val = (
        30000 if mode == "sample" else 258696
    )

    expected_updates = (
        2500 if mode == "sample" else 29500
    )

    if (
        result["epochs"] != 100
        or result["training_samples"] != expected_samples
        or result["validation_samples"] != expected_val
        or result["updates"] != expected_updates
    ):
        raise ValueError("Invalid training schedule")

    result.update({
        "language": language,
        "mode": mode,
        "repeat": repeat,
        "position": position,
        "process_seconds": process_time,
        "timestamp": datetime.now().isoformat()
    })

    result["training_throughput"] = (
        result["training_samples"]
        * result["epochs"]
        / result["training_seconds"]
    )

    result["peak_increase_mib"] = (
        result["peak_memory_mib"]
        - result["initial_memory_mib"]
    )

    return result


def verify_results(mode):
    differences = {}

    expected_shapes = {
        "weights": (70,),
        "history": (100, 3),
        "probabilities": (
            (30000,) if mode == "sample"
            else (258696,)
        )
    }

    for name in expected_shapes:
        cpp = np.loadtxt(
            CPP_DIR / f"shared_cpp_{mode}_{name}.csv",
            delimiter=","
        )

        py = np.loadtxt(
            CPP_DIR / f"shared_python_{mode}_{name}.csv",
            delimiter=","
        )

        if (
            cpp.shape != expected_shapes[name]
            or py.shape != expected_shapes[name]
        ):
            raise ValueError("Invalid output shape")

        if (
            not np.isfinite(cpp).all()
            or not np.isfinite(py).all()
        ):
            raise ValueError("Non-finite output")

        np.testing.assert_allclose(
            cpp, py,
            rtol=1e-8,
            atol=1e-10
        )

        differences[f"{name}_max_difference"] = (
            float(np.max(np.abs(cpp - py)))
        )

        if name == "probabilities":
            different = np.count_nonzero(
                (cpp >= 0.5) != (py >= 0.5)
            )

            differences["different_predictions"] = (
                int(different)
            )

            if different != 0:
                raise ValueError(
                    "Cross-language predictions differ"
                )

    print("Cross-language verification PASSED")

    return differences


def summarize_results(df):
    metrics = [
        "loading_seconds",
        "training_seconds",
        "prediction_seconds",
        "process_seconds",
        "peak_memory_mib",
        "peak_increase_mib",
        "training_throughput",
        "prediction_throughput",
        "accuracy",
        "best_loss"
    ]

    summary = []

    for (mode, language), group in df.groupby(
        ["mode", "language"]
    ):
        for metric in metrics:
            values = group[metric]

            summary.append({
                "mode": mode,
                "language": language,
                "metric": metric,
                "runs": len(values),
                "mean": values.mean(),
                "median": values.median(),
                "std": values.std(ddof=1),
                "min": values.min(),
                "max": values.max()
            })

    return pd.DataFrame(summary)


def main():
    METRICS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    run_id = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    run_dir = CPP_DIR / "benchmark_runs" / run_id

    run_dir.mkdir(
        parents=True,
        exist_ok=False
    )

    executable = BUILD_DIR / "benchmark_shared.exe"

    if not executable.is_file():
        raise FileNotFoundError(executable)

    results = []
    verifications = []

    total = REPEATS * 2 * 2
    completed_runs = 0

    print(f"Benchmark session: {run_id}")
    print(f"Total experiments: {total}")

    for mode in ["sample", "full"]:
        for repeat in range(1, REPEATS + 1):

            languages = (
                ["python", "cpp"]
                if repeat % 2 == 1
                else ["cpp", "python"]
            )

            for position, language in enumerate(
                languages, start=1
            ):
                result = run_benchmark(
                    language,
                    mode,
                    repeat,
                    position,
                    run_dir
                )

                results.append(result)

                completed_runs += 1

                pd.DataFrame(results).to_csv(
                    run_dir / "raw_results.csv",
                    index=False
                )

                print(
                    f"Progress: "
                    f"{completed_runs}/{total}",
                    flush=True
                )

                if completed_runs < total:
                    time.sleep(COOLDOWN)

            verification = verify_results(mode)

            verification.update({
                "mode": mode,
                "repeat": repeat
            })

            verifications.append(verification)

            pd.DataFrame(verifications).to_csv(
                run_dir / "verification.csv",
                index=False
            )

    df = pd.DataFrame(results)

    summary = summarize_results(df)

    df.to_csv(
        METRICS_DIR / "benchmark_raw_results.csv",
        index=False
    )

    summary.to_csv(
        METRICS_DIR / "benchmark_summary.csv",
        index=False
    )

    pd.DataFrame(verifications).to_csv(
        METRICS_DIR / "benchmark_verification.csv",
        index=False
    )

    configuration = {
        "run_id": run_id,
        "repeats": REPEATS,
        "cooldown_seconds": COOLDOWN,
        "epochs": 100,
        "batch_size": 4096,
        "learning_rate": 0.5,
        "l2": 0.000001,
        "threshold": 0.5,
        "numerical_threads": 1,
        "total_runs": completed_runs,
        "execution_order": "alternating",
        "compiler_flags": "/O2 /fp:precise"
    }

    with (
        METRICS_DIR / "benchmark_configuration.json"
    ).open("w", encoding="utf-8") as file:
        json.dump(configuration, file, indent=4)

    print("\nFinal benchmark summary:")

    selected = summary[
        summary["metric"].isin([
            "training_seconds",
            "prediction_seconds",
            "peak_memory_mib"
        ])
    ]

    print(selected.to_string(index=False))

    print(f"\nCompleted experiments: {completed_runs}")
    print(f"Successful comparisons: {len(verifications)}")
    print("All official benchmarks PASSED")


if __name__ == "__main__":
    main()