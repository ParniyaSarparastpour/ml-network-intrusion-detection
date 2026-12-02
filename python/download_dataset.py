"""Download and verify the selected CSE-CIC-IDS2018 files."""

import hashlib
import sys
import urllib.request
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data" / "raw" / "csecicids2018"

BASE_URL = (
    "https://github.com/Sami813/"
    "CyberXAI-CSE-IDS2018./"
    "releases/download/dataset-v1/"
)

DATASETS = {
    "Botnet-Friday-02-03-2018_TrafficForML_CICFlowMeter.parquet": {
        "size": 83481543,
        "sha256": (
            "4cd82632e2934593f73bea4b4f8e5f8b73"
            "dbe62c291f8b6600cb647b1e2c1e92"
        ),
    },

    "DDoS1-Tuesday-20-02-2018_TrafficForML_CICFlowMeter.parquet": {
        "size": 89492377,
        "sha256": (
            "0a2edf5910123c11634d8f938d1bb7d74"
            "a6c46d01687cc1e970942966f4d2262"
        ),
    },

    "DDoS2-Wednesday-21-02-2018_TrafficForML_CICFlowMeter.parquet": {
        "size": 33448003,
        "sha256": (
            "615f24a8feb234f5fb7e7314a8777ad8d"
            "19c00a51461ce7fb34f649e8fd7c3ee"
        ),
    },

    "Bruteforce-Wednesday-14-02-2018_TrafficForML_CICFlowMeter.parquet": {
        "size": 76430026,
        "sha256": (
            "c4aab044ce25349b6adbbccb25b8413fd"
            "327f68fff7822a6654490e8b1c99f30"
        ),
    },
}


def calculate_sha256(file_path):

    sha256 = hashlib.sha256()

    with file_path.open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            sha256.update(chunk)

    return sha256.hexdigest()


def verify_file(file_path, expected_size, expected_hash):

    if not file_path.is_file():
        return False

    if expected_size is not None:

        if file_path.stat().st_size != expected_size:
            return False

    return calculate_sha256(file_path) == expected_hash


def download_file(filename, metadata):

    destination = DATA_DIR / filename
    temporary_path = DATA_DIR / (filename + ".part")

    expected_size = metadata["size"]
    expected_hash = metadata["sha256"]

    print("\nFile:", filename)

    if verify_file(destination, expected_size, expected_hash):

        print("Status: ALREADY VERIFIED")
        print("Size:", destination.stat().st_size, "bytes")
        print("Download skipped.")

        return True

    url = BASE_URL + filename

    try:

        request = urllib.request.Request(
            url,
            headers={
                "User-Agent": "ML-IDS-Academic-Project"
            }
        )

        downloaded = 0

        with urllib.request.urlopen(
            request,
            timeout=60
        ) as response:

            with temporary_path.open("wb") as output:

                while True:

                    chunk = response.read(1024 * 1024)

                    if not chunk:
                        break

                    output.write(chunk)
                    downloaded += len(chunk)

                    if expected_size is not None:

                        percentage = downloaded / expected_size * 100

                        message = f"Progress: {percentage:.2f}%"

                    else:

                        message = (
                            f"Downloaded: "
                            f"{downloaded / 1024**2:.2f} MiB"
                        )

                    print(
                        "\r" + message,
                        end="",
                        flush=True
                    )

        print()

        if not verify_file(
            temporary_path,
            expected_size,
            expected_hash
        ):

            raise ValueError(
                "Size or SHA256 verification failed."
            )

        temporary_path.replace(destination)

        print("Status: DOWNLOAD VERIFIED")
        print("Size:", destination.stat().st_size, "bytes")

        return True

    except Exception as error:

        print("\nERROR:", error)

        if temporary_path.exists():
            temporary_path.unlink()

        return False


def main():

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("CSE-CIC-IDS2018 Dataset Acquisition")
    print("=" * 60)

    successful = 0

    for filename, metadata in DATASETS.items():

        if download_file(filename, metadata):
            successful += 1

    print("\n" + "=" * 60)

    print(
        f"Verified datasets: "
        f"{successful}/{len(DATASETS)}"
    )

    if successful == len(DATASETS):

        print("SUCCESS: All dataset files verified.")

        return 0

    print("FAILED: Some datasets could not be verified.")

    return 1


if __name__ == "__main__":
    sys.exit(main())