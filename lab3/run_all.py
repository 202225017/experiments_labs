"""Run the complete Experiment 3 pipeline.

The script expects the course dataset in ``student_package``. It downloads
only third-party pretrained weights and writes all generated artifacts to the
ignored ``outputs`` directory.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
PYTHON = sys.executable

STEPS = [
    ["src/data_audit.py"],
    ["src/experiment_classical.py"],
    ["src/experiment_transfer.py"],
    ["src/experiment_finetune.py"],
    ["src/experiment_ensemble_features.py"],
    ["src/experiment_dual_backbone.py"],
    ["src/experiment_tta_and_heads.py"],
    ["src/experiment_feature_mlp.py"],
    ["src/final_predict.py"],
    ["src/experiment_cifar_pretrained.py"],
    ["src/experiment_cifar_finetune.py"],
    [
        "src/experiment_cifar_finetune.py",
        "--blocks",
        "3",
        "--checkpoint",
        "cifar10_resnet20-4118986f.pt",
        "--name",
        "cifar20",
    ],
    [
        "src/experiment_cifar_finetune.py",
        "--name",
        "cifar56_seed2",
        "--seed",
        "20261124",
    ],
    [
        "src/experiment_cifar_finetune.py",
        "--name",
        "cifar56_seed3",
        "--seed",
        "20261125",
    ],
    ["src/final_predict_cifar.py"],
]

REQUIRED_DATA = [
    ROOT / "student_package" / "train.csv",
    ROOT / "student_package" / "sample_submission.csv",
    ROOT / "student_package" / "classes.csv",
    ROOT / "student_package" / "train",
    ROOT / "student_package" / "test",
]


def run(command: list[str]) -> None:
    print("\n$", " ".join(command), flush=True)
    subprocess.run([PYTHON, *command], cwd=ROOT, check=True)


def main() -> int:
    missing = [str(path.relative_to(ROOT)) for path in REQUIRED_DATA if not path.exists()]
    if missing:
        print("Missing required dataset paths:", file=sys.stderr)
        for path in missing:
            print(f"  - {path}", file=sys.stderr)
        print(
            "Copy the course-provided student_package contents into "
            f"{ROOT / 'student_package'} before running.",
            file=sys.stderr,
        )
        return 1

    environment = os.environ.copy()
    environment["KERAS_HOME"] = str(ROOT / ".keras")
    environment["PYTHONUTF8"] = "1"
    run(["src/download_pretrained_models.py"])
    for step in STEPS:
        print("\n$", " ".join(step), flush=True)
        subprocess.run([PYTHON, *step], cwd=ROOT, check=True, env=environment)
    print("\nCompleted. Final output: outputs/submission.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
