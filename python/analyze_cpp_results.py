from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    roc_curve,
    precision_recall_curve
)

from logistic_regression import stable_sigmoid


ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "processed"
CPP_DIR = DATA_DIR / "cpp"

METRICS_DIR = ROOT / "results" / "metrics"
FIGURES_DIR = ROOT / "results" / "figures"

METRICS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")


def calculate_metrics(y, probabilities, threshold=0.5):
    predictions = (probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y, predictions, labels=[0, 1]
    ).ravel()

    return {
        "threshold": threshold,
        "accuracy": accuracy_score(y, predictions),
        "precision": precision_score(
            y, predictions, zero_division=0
        ),
        "recall": recall_score(
            y, predictions, zero_division=0
        ),
        "f1": f1_score(
            y, predictions, zero_division=0
        ),
        "roc_auc": roc_auc_score(y, probabilities),
        "average_precision": average_precision_score(
            y, probabilities
        ),
        "false_positive_rate": fp / (fp + tn),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp
    }


def predict_from_weights(X, weights, bias):
    probabilities = np.empty(len(X), dtype=np.float64)

    batch_size = 50000

    for start in range(0, len(X), batch_size):
        end = min(start + batch_size, len(X))

        z = X[start:end] @ weights + bias

        probabilities[start:end] = stable_sigmoid(z)

    return probabilities


def save_figure(name):
    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / name,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close()


def main():
    predictions_df = pd.read_csv(
        CPP_DIR / "full_predictions.csv",

    )

    history = pd.read_csv(
        CPP_DIR / "full_history.csv",

    )

    weights_df = pd.read_csv(
        CPP_DIR / "full_weights.csv",

    )

    X_train = np.load(
        DATA_DIR / "X_train.npy",
        mmap_mode="r"
    )

    y_train = np.load(
        DATA_DIR / "y_train.npy",
        mmap_mode="r"
    )

    X_val = np.load(
        DATA_DIR / "X_val.npy",
        mmap_mode="r"
    )

    y_val = np.load(
        DATA_DIR / "y_val.npy",
        mmap_mode="r"
    )

    attack_labels = np.load(
        DATA_DIR / "labels_val.npy",
        allow_pickle=False
    )

    cpp_probabilities = predictions_df[
        "probability"
    ].to_numpy()

    cpp_predictions = predictions_df[
        "predicted"
    ].to_numpy()

    if not np.array_equal(
        predictions_df["row"].to_numpy(),
        np.arange(len(y_val))
    ):
        raise ValueError("Invalid prediction row order")

    if not np.array_equal(
        predictions_df["actual"].to_numpy(),
        y_val
    ):
        raise ValueError("Validation labels do not match")

    if not np.isfinite(cpp_probabilities).all():
        raise ValueError("Non-finite probabilities")

    if (
        np.any(cpp_probabilities < 0)
        or np.any(cpp_probabilities > 1)
    ):
        raise ValueError("Invalid probability range")

    if not np.array_equal(
        cpp_predictions,
        (cpp_probabilities >= 0.5).astype(int)
    ):
        raise ValueError("Prediction mismatch")

    weight_rows = weights_df[
        weights_df["index"] != "bias"
    ]

    weight_indices = weight_rows[
        "index"
    ].astype(int).to_numpy()

    if not np.array_equal(
        weight_indices,
        np.arange(X_train.shape[1])
    ):
        raise ValueError("Invalid weight order")

    weights = weight_rows["weight"].to_numpy()

    bias = float(
        weights_df.loc[
            weights_df["index"] == "bias",
            "weight"
        ].iloc[0]
    )

    if not np.isfinite(weights).all():
        raise ValueError("Invalid model weights")

    if not np.isfinite(bias):
        raise ValueError("Invalid model bias")

    print("Checking saved model parameters...")

    restored_probabilities = predict_from_weights(
        X_val, weights, bias
    )

    max_difference = np.max(
        np.abs(
            restored_probabilities - cpp_probabilities
        )
    )

    same_predictions = np.array_equal(
        (restored_probabilities >= 0.5).astype(int),
        cpp_predictions
    )

    print(
        f"Maximum probability difference: "
        f"{max_difference:.17e}"
    )

    print(
        f"Identical predicted classes: "
        f"{same_predictions}"
    )

    if max_difference > 1e-10 or not same_predictions:
        raise ValueError("Model parameter verification failed")

    print("Model parameter verification: PASSED")

    val_metrics = calculate_metrics(
        y_val, cpp_probabilities
    )

    print("\nValidation metrics:")

    for name, value in val_metrics.items():
        print(f"{name}: {value:.8f}")

    pd.DataFrame([val_metrics]).to_csv(
        METRICS_DIR / "cpp_logistic_regression_validation.csv",
        index=False
    )

    print("\nCalculating training metrics...")

    train_probabilities = predict_from_weights(
        X_train, weights, bias
    )

    train_metrics = calculate_metrics(
        y_train, train_probabilities
    )

    gap = (
        train_metrics["accuracy"]
        - val_metrics["accuracy"]
    )

    comparison = pd.DataFrame([
        {"split": "train", **train_metrics},
        {"split": "validation", **val_metrics}
    ])

    comparison.to_csv(
        METRICS_DIR / "cpp_logistic_regression_gap.csv",
        index=False
    )

    print(
        f"Training accuracy: "
        f"{train_metrics['accuracy']:.8f}"
    )

    print(
        f"Validation accuracy: "
        f"{val_metrics['accuracy']:.8f}"
    )

    print(f"Accuracy gap: {gap:.8f}")

    attack_results = []

    print("\nAttack-specific recall:")

    for attack in np.unique(attack_labels):
        if attack == "Benign":
            continue

        mask = attack_labels == attack

        total = int(mask.sum())

        detected = int(
            np.count_nonzero(cpp_predictions[mask] == 1)
        )

        missed = total - detected

        attack_recall = detected / total

        attack_results.append({
            "attack": attack,
            "total": total,
            "detected": detected,
            "missed": missed,
            "recall": attack_recall
        })

        print(
            f"{attack}: {detected}/{total}, "
            f"recall={attack_recall:.8f}"
        )

    pd.DataFrame(attack_results).to_csv(
        METRICS_DIR / "cpp_logistic_regression_attack_recall.csv",
        index=False
    )

    history.to_csv(
        METRICS_DIR / "cpp_logistic_regression_history.csv",
        index=False
    )

    plt.figure(figsize=(8, 5))

    plt.plot(
        history["epoch"],
        history["train_loss"],
        label="Training loss"
    )

    plt.plot(
        history["epoch"],
        history["val_loss"],
        label="Validation loss"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Regularized loss")
    plt.title("C++ Logistic Regression Convergence")
    plt.legend()

    save_figure(
        "cpp_logistic_regression_convergence.png"
    )

    cm = confusion_matrix(
        y_val, cpp_predictions, labels=[0, 1]
    )

    plt.figure(figsize=(6, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Benign", "Attack"],
        yticklabels=["Benign", "Attack"]
    )

    plt.xlabel("Predicted class")
    plt.ylabel("Actual class")
    plt.title("C++ Logistic Regression Confusion Matrix")

    save_figure(
        "cpp_logistic_regression_confusion_matrix.png"
    )

    fpr, tpr, _ = roc_curve(
        y_val, cpp_probabilities
    )

    plt.figure(figsize=(7, 5))

    plt.plot(
        fpr,
        tpr,
        label=f"AUC = {val_metrics['roc_auc']:.6f}"
    )

    plt.plot([0, 1], [0, 1], "--", color="gray")

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("C++ Logistic Regression ROC Curve")
    plt.legend()

    save_figure(
        "cpp_logistic_regression_roc.png"
    )

    precision, recall, _ = precision_recall_curve(
        y_val, cpp_probabilities
    )

    plt.figure(figsize=(7, 5))

    plt.plot(
        recall,
        precision,
        label=(
            f"AP = "
            f"{val_metrics['average_precision']:.6f}"
        )
    )

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("C++ Logistic Regression PR Curve")
    plt.legend()

    save_figure(
        "cpp_logistic_regression_pr.png"
    )

    threshold_results = []

    for threshold in np.arange(1, 10) / 10:
        threshold_results.append(
            calculate_metrics(
                y_val,
                cpp_probabilities,
                threshold
            )
        )

    threshold_df = pd.DataFrame(threshold_results)

    threshold_df.to_csv(
        METRICS_DIR / "cpp_logistic_regression_thresholds.csv",
        index=False
    )

    plt.figure(figsize=(8, 5))

    for metric in ["precision", "recall", "f1"]:
        plt.plot(
            threshold_df["threshold"],
            threshold_df[metric],
            marker="o",
            label=metric
        )

    plt.xlabel("Classification threshold")
    plt.ylabel("Score")
    plt.title("C++ Logistic Regression Threshold Analysis")
    plt.legend()

    save_figure(
        "cpp_logistic_regression_thresholds.png"
    )

    print("\nThreshold analysis:")

    print(
        threshold_df[
            [
                "threshold",
                "precision",
                "recall",
                "f1",
                "fp",
                "fn"
            ]
        ].to_string(index=False)
    )

    print("\nAll C++ result analyses completed")


if __name__ == "__main__":
    main()
