from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

from export_cpp_data import (
    export_features,
    export_labels,
    verify_export,
    calculate_hash
)


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"
OUTPUT_DIR = DATA_DIR / "cpp"


def export_sample(split, sample_size):
    X = np.load(
        DATA_DIR / f"X_{split}.npy",
        mmap_mode="r"
    )

    y = np.load(
        DATA_DIR / f"y_{split}.npy",
        mmap_mode="r"
    )

    labels = np.load(
        DATA_DIR / f"labels_{split}.npy",
        allow_pickle=False
    )

    indices, _ = train_test_split(
        np.arange(len(y)),
        train_size=sample_size,
        random_state=42,
        stratify=labels
    )

    sample_X = X[indices]
    sample_y = y[indices]
    sample_labels = labels[indices]

    feature_path = (
        OUTPUT_DIR / f"X_{split}_sample.bin"
    )

    label_path = (
        OUTPUT_DIR / f"y_{split}_sample.bin"
    )

    export_features(sample_X, feature_path)
    export_labels(sample_y, label_path)

    verify_export(
        sample_X,
        sample_y,
        feature_path,
        label_path
    )

    np.save(
        OUTPUT_DIR / f"indices_{split}_sample.npy",
        indices
    )

    print(f"\nSplit: {split}")
    print(f"Shape: {sample_X.shape}")

    names, counts = np.unique(
        sample_labels,
        return_counts=True
    )

    for name, count in zip(names, counts):
        print(f"{name}: {count}")

    print(f"Feature SHA256: {calculate_hash(feature_path)}")
    print(f"Label SHA256: {calculate_hash(label_path)}")
    print("Sample verification: PASSED")


def main():
    export_sample("train", 100000)
    export_sample("val", 30000)

    print("\nSample preparation completed")


if __name__ == "__main__":
    main()