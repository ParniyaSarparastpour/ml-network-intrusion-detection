from pathlib import Path
import json

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "processed"

CPP_DIR = DATA_DIR / "cpp"

MODEL_DIR = ROOT / "results" / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)


def main():
    df = pd.read_csv(
        CPP_DIR / "full_weights.csv",
        dtype=str
    )

    weight_rows = df[df["index"] != "bias"]

    indices = weight_rows["index"].astype(int).to_numpy()

    weights = np.array(
        [float(value) for value in weight_rows["weight"]],
        dtype=np.float64
    )

    bias_rows = df[df["index"] == "bias"]

    if len(bias_rows) != 1:
        raise ValueError("Invalid bias count")

    bias = float(bias_rows["weight"].iloc[0])

    if len(weights) != 69:
        raise ValueError("Invalid weight count")

    if not np.array_equal(
        indices, np.arange(len(weights))
    ):
        raise ValueError("Invalid weight order")

    if not np.isfinite(weights).all():
        raise ValueError("Invalid weights")

    if not np.isfinite(bias):
        raise ValueError("Invalid bias")

    threshold = 0.5

    model_path = (
        MODEL_DIR / "logistic_regression_cpp.txt"
    )

    with model_path.open("w", encoding="utf-8") as file:
        file.write("ML_IDS_LR_V1\n")
        file.write(f"{len(weights)}\n")
        file.write(f"{bias:.17g}\n")
        file.write(f"{threshold:.17g}\n")

        for weight in weights:
            file.write(f"{weight:.17g}\n")

    with (
        DATA_DIR / "preprocessing_parameters.json"
    ).open(encoding="utf-8") as file:
        preprocessing = json.load(file)

    feature_names = preprocessing["final_features"]

    if len(feature_names) != len(weights):
        raise ValueError("Feature count mismatch")

    metadata = {
        "model_type": "logistic_regression",
        "implementation": "cpp_from_scratch",
        "format_version": "ML_IDS_LR_V1",
        "feature_names": feature_names,
        "weights": weights.tolist(),
        "bias": bias,
        "threshold": threshold,
        "training_samples": 1207247,
        "validation_samples": 258696,
        "learning_rate": 0.5,
        "epochs_completed": 100,
        "best_epoch": 100,
        "batch_size": 4096,
        "l2": 0.000001,
        "random_seed": 42,
        "preprocessing": preprocessing
    }

    metadata_path = (
        MODEL_DIR / "logistic_regression_cpp.json"
    )

    with metadata_path.open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(metadata, file, indent=4)

    print(f"Weights: {len(weights)}")
    print(f"Bias: {bias:.17g}")
    print(f"Threshold: {threshold}")
    print(f"Weight norm: {np.linalg.norm(weights):.10f}")
    print(f"Model size: {model_path.stat().st_size} bytes")
    print("Model file saved")
    print("Model metadata saved")
    print("Model export completed successfully")


if __name__ == "__main__":
    main()