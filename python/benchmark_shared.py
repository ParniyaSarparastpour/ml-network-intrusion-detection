from pathlib import Path
import struct
import sys
import time

import numpy as np
import psutil

from threadpoolctl import (
    threadpool_limits,
    threadpool_info
)

from logistic_regression import LogisticRegression
from benchmark_gradients import calculate_gradients


ROOT = Path(__file__).resolve().parents[1]
CPP_DIR = ROOT / "data" / "processed" / "cpp"

EPOCHS = 100
BATCH_SIZE = 4096
LEARNING_RATE = 0.5
L2 = 0.000001

PROCESS = psutil.Process()


def get_memory():
    info = PROCESS.memory_info()

    mib = 1024 ** 2

    return (
        info.rss / mib,
        info.peak_wset / mib
    )


def load_dataset(split, suffix):
    feature_path = CPP_DIR / f"X_{split}{suffix}.bin"
    label_path = CPP_DIR / f"y_{split}{suffix}.bin"

    with feature_path.open("rb") as file:
        rows, cols = struct.unpack(
            "<QQ", file.read(16)
        )

        X = np.fromfile(
            file, dtype="<f8"
        ).reshape(rows, cols)

    with label_path.open("rb") as file:
        count = struct.unpack(
            "<Q", file.read(8)
        )[0]

        y = np.fromfile(
            file, dtype=np.uint8
        )

    if count != rows or len(y) != rows:
        raise ValueError("Invalid label count")

    return X, y.astype(np.float64)


def train_shared(X, y, X_val, y_val, order_path):
    model = LogisticRegression(
        learning_rate=LEARNING_RATE,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        l2=L2
    )

    start = time.perf_counter()

    if not np.isfinite(X).all():
        raise ValueError("Invalid training features")

    if not np.isfinite(X_val).all():
        raise ValueError("Invalid validation features")

    if not np.isin(y, [0, 1]).all():
        raise ValueError("Invalid training labels")

    if not np.isin(y_val, [0, 1]).all():
        raise ValueError("Invalid validation labels")

    model.weights = np.zeros(
        X.shape[1], dtype=np.float64
    )

    model.bias = 0.0

    best_loss = float("inf")
    best_epoch = 0
    best_weights = None
    best_bias = 0.0

    history = []
    updates = 0

    with order_path.open("rb") as file:
        epochs, samples = struct.unpack(
            "<QQ", file.read(16)
        )

        if epochs < EPOCHS or samples != len(X):
            raise ValueError(
                "Invalid shared order dimensions"
            )

        for epoch in range(EPOCHS):
            indices = np.fromfile(
                file,
                dtype="<u4",
                count=samples
            )

            if len(indices) != samples:
                raise ValueError(
                    "Incomplete shared order"
                )

            for offset in range(
                0, samples, BATCH_SIZE
            ):
                idx = indices[
                    offset:offset + BATCH_SIZE
                ]

                dw, db = calculate_gradients(
                    X[idx],
                    y[idx],
                    model.weights,
                    model.bias,
                    L2
                )

                model.weights -= LEARNING_RATE * dw
                model.bias -= LEARNING_RATE * db

                updates += 1

            train_loss = model.evaluate_loss(X, y)

            val_loss = model.evaluate_loss(
                X_val, y_val
            )

            if not np.isfinite(train_loss):
                raise ValueError(
                    "Invalid training loss"
                )

            if not np.isfinite(val_loss):
                raise ValueError(
                    "Invalid validation loss"
                )

            history.append([
                train_loss,
                val_loss,
                LEARNING_RATE
            ])

            if val_loss < best_loss:
                best_loss = val_loss
                best_epoch = epoch + 1

                best_weights = model.weights.copy()
                best_bias = model.bias

    model.weights = best_weights
    model.bias = best_bias

    training_time = time.perf_counter() - start

    return (
        model,
        np.asarray(history),
        best_epoch,
        best_loss,
        updates,
        training_time
    )


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "sample"

    if mode not in ("sample", "full"):
        raise ValueError("Invalid experiment mode")

    suffix = "_sample" if mode == "sample" else ""

    initial_memory, initial_peak = get_memory()

    load_start = time.perf_counter()

    X, y = load_dataset("train", suffix)
    X_val, y_val = load_dataset("val", suffix)

    load_time = time.perf_counter() - load_start

    loaded_memory, loaded_peak = get_memory()

    order_path = (
        CPP_DIR / f"shared_orders_{mode}.bin"
    )

    print(f"Experiment: {mode}")
    print(f"Training samples: {len(X)}")
    print(f"Validation samples: {len(X_val)}")

    with threadpool_limits(limits=1):

        pools = threadpool_info()

        if not pools:
            raise RuntimeError(
                "No numerical thread pool detected"
            )

        for pool in pools:
            if pool["num_threads"] != 1:
                raise RuntimeError(
                    "Thread limit not applied"
                )

        print("Thread limit: PASSED")
        print("Training started...", flush=True)

        (
            model,
            history,
            best_epoch,
            best_loss,
            updates,
            training_time
        ) = train_shared(
            X, y, X_val, y_val, order_path
        )

        trained_memory, trained_peak = get_memory()

        start = time.perf_counter()

        probabilities = model.predict_proba(X_val)

        prediction_time = time.perf_counter() - start

        predicted_memory, predicted_peak = get_memory()

    predictions = (
        probabilities >= 0.5
    ).astype(int)

    accuracy = np.mean(predictions == y_val)

    expected_updates = (
        (len(X) + BATCH_SIZE - 1) // BATCH_SIZE
    ) * EPOCHS

    if updates != expected_updates:
        raise ValueError("Invalid update count")

    parameters = np.append(
        model.weights, model.bias
    )

    prefix = CPP_DIR / f"shared_python_{mode}"

    np.savetxt(
        f"{prefix}_weights.csv",
        parameters,
        fmt="%.17g"
    )

    np.savetxt(
        f"{prefix}_history.csv",
        history,
        delimiter=",",
        fmt="%.17g"
    )

    np.savetxt(
        f"{prefix}_probabilities.csv",
        probabilities,
        fmt="%.17g"
    )

    print(f"\nCompleted epochs: {len(history)}")
    print(f"Parameter updates: {updates}")
    print(f"Best epoch: {best_epoch}")
    print(f"Best loss: {best_loss:.10f}")
    print(f"Accuracy: {accuracy:.10f}")

    print(f"Loading time: {load_time:.10f} seconds")
    print(f"Training time: {training_time:.10f} seconds")
    print(f"Prediction time: {prediction_time:.10f} seconds")

    print("\nMemory statistics:")

    print(f"Initial memory: {initial_memory:.4f} MiB")
    print(f"Initial peak: {initial_peak:.4f} MiB")
    print(f"Loaded memory: {loaded_memory:.4f} MiB")
    print(f"Loaded peak: {loaded_peak:.4f} MiB")
    print(f"Trained memory: {trained_memory:.4f} MiB")
    print(f"Trained peak: {trained_peak:.4f} MiB")
    print(f"Predicted memory: {predicted_memory:.4f} MiB")
    print(f"Peak memory: {predicted_peak:.4f} MiB")

    throughput = len(X_val) / prediction_time

    print(
        f"Prediction throughput: "
        f"{throughput:.2f} samples/second"
    )

    print("\nPython benchmark PASSED")


if __name__ == "__main__":
    main()