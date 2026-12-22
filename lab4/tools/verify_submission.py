"""Validate the required submission format and numeric values."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--submission", default="submission.csv")
    parser.add_argument("--template", default="sample_submission.csv")
    args = parser.parse_args()
    submission_path = ROOT / args.submission
    template_path = ROOT / args.template
    submission = pd.read_csv(submission_path, encoding="utf-8")
    template = pd.read_csv(template_path, encoding="utf-8")
    predictions = submission.iloc[:, 1:].to_numpy(dtype=np.float64)

    assert submission.shape == (3389, 97), submission.shape
    assert list(submission.columns) == list(template.columns)
    assert submission.iloc[:, 0].equals(template.iloc[:, 0])
    assert np.isfinite(predictions).all()
    assert submission.isna().sum().sum() == 0

    print("Submission verified successfully")
    print("  shape:", submission.shape)
    print("  predictions:", predictions.size)
    print("  range:", float(predictions.min()), "to", float(predictions.max()))
    print("  mean/std:", float(predictions.mean()), float(predictions.std()))


if __name__ == "__main__":
    main()
