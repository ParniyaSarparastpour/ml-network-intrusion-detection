from pathlib import Path
import platform
import sys
import json

import numpy as np
import psutil

from threadpoolctl import (
    threadpool_info,
    threadpool_limits
)


ROOT = Path(__file__).resolve().parents[1]

OUTPUT_DIR = ROOT / "results" / "metrics"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    memory = psutil.virtual_memory()

    information = {
        "operating_system": platform.platform(),
        "architecture": platform.machine(),
        "processor": platform.processor(),
        "physical_cores": psutil.cpu_count(logical=False),
        "logical_cores": psutil.cpu_count(logical=True),
        "total_ram_gib": memory.total / 1024**3,
        "python_version": sys.version,
        "numpy_version": np.__version__,
        "default_threadpools": threadpool_info()
    }

    with threadpool_limits(limits=1):
        information["limited_threadpools"] = (
            threadpool_info()
        )

    output_path = (
        OUTPUT_DIR / "benchmark_environment.json"
    )

    with output_path.open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(information, file, indent=4)

    print(json.dumps(information, indent=4))

    print("\nBenchmark environment saved successfully")


if __name__ == "__main__":
    main()