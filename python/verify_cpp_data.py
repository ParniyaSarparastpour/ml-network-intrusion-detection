from pathlib import Path
import hashlib

import numpy as np


ROOT = Path(__file__).resolve().parents[1]

PROCESSED_DIR = ROOT / "data" / "processed"

CPP_DIR = PROCESSED_DIR / "cpp"

BATCH_SIZE = 50000


def verify_split(split):
    X = np.load(
        PROCESSED_DIR / f"X_{split}.npy",
        mmap_mode="r",
        allow_pickle=False
    )

    y = np.load(
        PROCESSED_DIR / f"y_{split}.npy",
        mmap_mode="r",
        allow_pickle=False
    )

    feature_path = (
        CPP_DIR / f"X_{split}_roundtrip.bin"
    )

    label_path = (
        CPP_DIR / f"y_{split}_roundtrip.bin"
    )

    if feature_path.stat().st_size != X.size * 8:
        raise ValueError("Invalid feature file size")

    if label_path.stat().st_size != y.size:
        raise ValueError("Invalid label file size")

    cpp_X = np.memmap(
        feature_path,
        dtype="<f8",
        mode="r",
        shape=X.shape
    )

    cpp_y = np.memmap(
        label_path,
        dtype=np.uint8,
        mode="r",
        shape=y.shape
    )

    max_error = 0.0
    different_values = 0

    python_hash = hashlib.sha256()
    cpp_hash = hashlib.sha256()

    for start in range(0, len(X), BATCH_SIZE):
        end = min(start + BATCH_SIZE, len(X))

        original = np.ascontiguousarray(
            X[start:end],
            dtype="<f8"
        )

        restored = cpp_X[start:end]

        difference = np.abs(original - restored)

        max_error = max(
            max_error,
            float(difference.max())
        )

        different_values += int(
            np.count_nonzero(original != restored)
        )

        python_hash.update(original.tobytes())
        cpp_hash.update(restored.tobytes())

    different_labels = np.count_nonzero(y != cpp_y)

    same_hash = (
        python_hash.hexdigest()
        == cpp_hash.hexdigest()
    )

    print(f"\nSplit: {split}")
    print(f"Shape: {X.shape}")
    print(f"Compared features: {X.size:,}")
    print(f"Compared labels: {y.size:,}")
    print(f"Maximum feature difference: {max_error:.17e}")
    print(f"Different feature values: {different_values}")
    print(f"Different labels: {different_labels}")
    print(f"Identical feature bytes: {same_hash}")

    if (
        different_values != 0
        or different_labels != 0
        or not same_hash
    ):
        raise ValueError("Cross-language verification failed")

    print("Cross-language verification: PASSED")


def main():
    for split in ("train", "val"):
        verify_split(split)

    print("\nAll cross-language checks PASSED")


if __name__ == "__main__":
    main()