"""Verify packages and assignment-data shapes without using test labels."""

import argparse
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-dir",
        default=str(ROOT),
        help="Directory containing the original assignment .npy and template files.",
    )
    args = parser.parse_args()
    data_root = Path(args.data_dir).resolve()
    required = {
        "train_x.npy": (13673, 168, 6),
        "train_y.npy": (13673, 96),
        "test_x.npy": (3389, 168, 6),
    }
    artifacts = {}
    for name, shape in required.items():
        path = data_root / name
        if not path.exists():
            raise FileNotFoundError(
                f"Missing {path}. Data files are intentionally excluded from GitHub; "
                "place them in the lab4 directory before running experiments."
            )
        array = np.load(path, mmap_mode="r")
        if tuple(array.shape) != shape:
            raise ValueError(f"{name}: expected shape {shape}, got {array.shape}")
        if not np.isfinite(array).all():
            raise ValueError(f"{name}: contains NaN or infinity")
        artifacts[name] = {
            "shape": list(array.shape),
            "dtype": str(array.dtype),
            "finite": True,
        }
    template = data_root / "sample_submission.csv"
    if not template.exists():
        raise FileNotFoundError(
            f"Missing {template}. Place the template CSV in the lab4 directory."
        )
    print("Assignment files verified:")
    for name, info in artifacts.items():
        print(f"  {name}: {info}")
    print(f"  sample_submission.csv: {template.stat().st_size} bytes")


if __name__ == "__main__":
    main()
