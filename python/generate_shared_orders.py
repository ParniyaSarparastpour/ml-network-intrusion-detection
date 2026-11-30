from pathlib import Path
import struct
import hashlib

import numpy as np


ROOT = Path(__file__).resolve().parents[1]

OUTPUT_DIR = ROOT / "data" / "processed" / "cpp"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
EPOCHS = 100


def calculate_hash(path):
    sha256 = hashlib.sha256()

    with path.open("rb") as file:
        while True:
            chunk = file.read(1024 * 1024)

            if not chunk:
                break

            sha256.update(chunk)

    return sha256.hexdigest()


def generate_orders(name, n_samples):
    rng = np.random.default_rng(SEED)

    path = OUTPUT_DIR / f"shared_orders_{name}.bin"

    with path.open("wb") as file:
        file.write(
            struct.pack("<QQ", EPOCHS, n_samples)
        )

        for epoch in range(EPOCHS):
            indices = rng.permutation(n_samples)

            indices = np.asarray(
                indices,
                dtype="<u4"
            )

            indices.tofile(file)

            if (epoch + 1) % 10 == 0:
                print(
                    f"{name}: "
                    f"{epoch + 1}/{EPOCHS} epochs generated"
                )

    expected_size = (
        16 + EPOCHS * n_samples * 4
    )

    if path.stat().st_size != expected_size:
        raise ValueError("Invalid order file size")

    print(f"\nExperiment: {name}")
    print(f"Samples: {n_samples}")
    print(f"Epochs: {EPOCHS}")
    print(f"File size: {path.stat().st_size:,} bytes")
    print(f"SHA256: {calculate_hash(path)}")
    print("Order generation: PASSED\n")


def main():
    generate_orders("sample", 100000)

    generate_orders("full", 1207247)

    print("All shared orders generated successfully")


if __name__ == "__main__":
    main()