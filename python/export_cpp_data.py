from pathlib import Path
import struct
import hashlib

import numpy as np


ROOT = Path(__file__).resolve().parents[1]

PROCESSED_DIR = ROOT / "data" / "processed"

OUTPUT_DIR = PROCESSED_DIR / "cpp"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 50000


def calculate_hash(path):
    sha256 = hashlib.sha256()

    with path.open("rb") as file:
        while True:
            chunk = file.read(1024 * 1024)

            if not chunk:
                break

            sha256.update(chunk)

    return sha256.hexdigest()


def export_features(X, path):
    rows, cols = X.shape

    with path.open("wb") as file:
        file.write(struct.pack("<QQ", rows, cols))

        for start in range(0, rows, BATCH_SIZE):
            batch = np.ascontiguousarray(
                X[start:start + BATCH_SIZE],
                dtype="<f8"
            )

            if not np.isfinite(batch).all():
                raise ValueError("Non-finite features")

            batch.tofile(file)

    expected_size = 16 + rows * cols * 8

    if path.stat().st_size != expected_size:
        raise ValueError("Invalid feature file size")


def export_labels(y, path):
    if not np.isin(y, [0, 1]).all():
        raise ValueError("Invalid binary labels")

    labels = np.ascontiguousarray(
        y,
        dtype=np.uint8
    )

    with path.open("wb") as file:
        file.write(struct.pack("<Q", len(labels)))

        labels.tofile(file)

    expected_size = 8 + len(labels)

    if path.stat().st_size != expected_size:
        raise ValueError("Invalid label file size")


def verify_export(X, y, feature_path, label_path):
    with feature_path.open("rb") as file:
        rows, cols = struct.unpack(
            "<QQ",
            file.read(16)
        )

    with label_path.open("rb") as file:
        label_count = struct.unpack(
            "<Q",
            file.read(8)
        )[0]

    if (rows, cols) != X.shape:
        raise ValueError("Feature shape mismatch")

    if label_count != len(y):
        raise ValueError("Label count mismatch")

    exported_X = np.memmap(
        feature_path,
        dtype="<f8",
        mode="r",
        offset=16,
        shape=(rows, cols)
    )

    exported_y = np.memmap(
        label_path,
        dtype=np.uint8,
        mode="r",
        offset=8,
        shape=(label_count,)
    )

    for start in range(0, rows, BATCH_SIZE):
        end = min(start + BATCH_SIZE, rows)

        if not np.array_equal(
            X[start:end],
            exported_X[start:end]
        ):
            raise ValueError("Feature values changed")

    if not np.array_equal(y, exported_y):
        raise ValueError("Label values changed")


def export_split(split):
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

    if X.ndim != 2 or y.ndim != 1:
        raise ValueError("Invalid array dimensions")

    if X.dtype != np.float64:
        raise ValueError("Unexpected feature dtype")

    if len(X) != len(y):
        raise ValueError("Sample count mismatch")

    if X.shape[1] != 69:
        raise ValueError("Unexpected feature count")

    feature_path = OUTPUT_DIR / f"X_{split}.bin"

    label_path = OUTPUT_DIR / f"y_{split}.bin"

    export_features(X, feature_path)

    export_labels(y, label_path)

    verify_export(
        X,
        y,
        feature_path,
        label_path
    )

    print(f"\nSplit: {split}")
    print(f"Feature shape: {X.shape}")
    print(f"Feature dtype: {X.dtype}")
    print(f"Labels: {len(y)}")

    print(f"Benign: {np.count_nonzero(y == 0)}")
    print(f"Attack: {np.count_nonzero(y == 1)}")

    print(f"Feature file: {feature_path.stat().st_size:,} bytes")
    print(f"Label file: {label_path.stat().st_size:,} bytes")

    print(f"Feature SHA256: {calculate_hash(feature_path)}")
    print(f"Label SHA256: {calculate_hash(label_path)}")

    print("Exact verification: PASSED")


def main():
    for split in ("train", "val"):
        export_split(split)

    print("\nAll exports completed successfully")


if __name__ == "__main__":
    main()