from pathlib import Path
import struct

import numpy as np

from generate_shared_orders import calculate_hash


ROOT = Path(__file__).resolve().parents[1]

CPP_DIR = ROOT / "data" / "processed" / "cpp"

EXPECTED_HASHES = {
    "sample": (
        "50409882d5bc8a301bcc034ee2624e9ce"
        "b38bab32e130bbd72638e27793ec86c"
    ),
    "full": (
        "40c8161082a3064304ae95a4420d59fc5"
        "1feacdfb167e98a90f94fe6716d9a3d"
    )
}


def verify_orders(name, expected_samples):
    path = CPP_DIR / f"shared_orders_{name}.bin"

    with path.open("rb") as file:
        epochs, samples = struct.unpack(
            "<QQ", file.read(16)
        )

    if epochs != 100 or samples != expected_samples:
        raise ValueError("Invalid order dimensions")

    expected_size = 16 + epochs * samples * 4

    if path.stat().st_size != expected_size:
        raise ValueError("Invalid order file size")

    if calculate_hash(path) != EXPECTED_HASHES[name]:
        raise ValueError("SHA256 mismatch")

    orders = np.memmap(
        path,
        dtype="<u4",
        mode="r",
        offset=16,
        shape=(epochs, samples)
    )

    rng = np.random.default_rng(42)

    print(f"\nExperiment: {name}")
    print(f"Epochs: {epochs}")
    print(f"Samples: {samples}")

    print("First 10 indices:")
    print(*orders[0, :10])

    for epoch in range(epochs):
        expected = rng.permutation(samples)

        if not np.array_equal(
            orders[epoch], expected
        ):
            raise ValueError(
                f"Order mismatch at epoch {epoch + 1}"
            )

        if (epoch + 1) % 20 == 0:
            print(
                f"Verified epochs: "
                f"{epoch + 1}/{epochs}"
            )

    print("SHA256 verification: PASSED")
    print("Exact order verification: PASSED")


def main():
    verify_orders("sample", 100000)
    verify_orders("full", 1207247)

    print("\nAll shared order checks PASSED")


if __name__ == "__main__":
    main()