from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "student_package"
OUT = ROOT / "outputs"
ASSETS = OUT / "assets"
LOGS = OUT / "logs"


def image_digest(path: Path) -> str:
    with Image.open(path) as image:
        return hashlib.sha256(image.convert("RGB").tobytes()).hexdigest()


def main() -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(PACKAGE / "train.csv", dtype={"image_id": str})
    classes_df = pd.read_csv(PACKAGE / "classes.csv")
    submission = pd.read_csv(PACKAGE / "sample_submission.csv", dtype={"image_id": str})

    train_paths = [PACKAGE / "train" / f"{image_id}.png" for image_id in train_df["image_id"]]
    test_ids = submission["image_id"].tolist()
    test_paths = [PACKAGE / "test" / f"{image_id}.png" for image_id in test_ids]

    missing_train = [str(path) for path in train_paths if not path.exists()]
    missing_test = [str(path) for path in test_paths if not path.exists()]
    assert not missing_train and not missing_test, (missing_train[:5], missing_test[:5])

    records = []
    train_digests: dict[str, list[str]] = {}
    test_digests: dict[str, list[str]] = {}
    for split, paths, ids in [
        ("train", train_paths, train_df["image_id"].tolist()),
        ("test", test_paths, test_ids),
    ]:
        for path, image_id in zip(paths, ids):
            with Image.open(path) as image:
                rgb = image.convert("RGB")
                pixels = np.asarray(rgb, dtype=np.uint8)
                digest = hashlib.sha256(pixels.tobytes()).hexdigest()
                records.append(
                    {
                        "split": split,
                        "image_id": image_id,
                        "width": rgb.width,
                        "height": rgb.height,
                        "mode": image.mode,
                        "digest": digest,
                        "mean_r": float(pixels[:, :, 0].mean()),
                        "mean_g": float(pixels[:, :, 1].mean()),
                        "mean_b": float(pixels[:, :, 2].mean()),
                        "std_rgb": float(pixels.std()),
                    }
                )
                target = train_digests if split == "train" else test_digests
                target.setdefault(digest, []).append(image_id)

    metadata = pd.DataFrame(records)
    train_meta = metadata[metadata["split"] == "train"].copy()
    train_meta = train_meta.merge(train_df, on="image_id", validate="one_to_one")
    train_meta = train_meta.merge(classes_df, on="label", validate="many_to_one")
    train_meta.to_csv(OUT / "train_metadata.csv", index=False)
    metadata.to_csv(OUT / "image_metadata.csv", index=False)

    label_counts = (
        train_meta.groupby(["label", "class"])
        .size()
        .reset_index(name="count")
        .sort_values("label")
    )
    label_counts["fraction"] = label_counts["count"] / len(train_meta)
    label_counts.to_csv(OUT / "class_distribution.csv", index=False)

    duplicate_train = {k: v for k, v in train_digests.items() if len(v) > 1}
    duplicate_test = {k: v for k, v in test_digests.items() if len(v) > 1}
    cross_split_duplicates = sorted(set(train_digests) & set(test_digests))
    duplicate_report = {
        "train_duplicate_groups": duplicate_train,
        "test_duplicate_groups": duplicate_test,
        "cross_split_duplicate_groups": [
            {"train": train_digests[digest], "test": test_digests[digest]}
            for digest in cross_split_duplicates
        ],
    }
    (OUT / "duplicate_report.json").write_text(
        json.dumps(duplicate_report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("DATA_AUDIT")
    print(f"train_rows={len(train_df)} unique_train_ids={train_df.image_id.nunique()}")
    print(f"test_rows={len(submission)} unique_test_ids={submission.image_id.nunique()}")
    print(f"labels={sorted(train_df.label.unique().tolist())}")
    print("class_counts")
    print(label_counts.to_string(index=False))
    print(
        "image_size_counts="
        + str(metadata.groupby(["width", "height"]).size().to_dict())
    )
    print(f"train_unique_hashes={len(train_digests)} duplicate_train_groups={len(duplicate_train)}")
    print(f"test_unique_hashes={len(test_digests)} duplicate_test_groups={len(duplicate_test)}")
    print(f"cross_split_duplicate_groups={len(cross_split_duplicates)}")
    print(
        f"pixel_mean_rgb={metadata[['mean_r','mean_g','mean_b']].mean().round(3).to_dict()}"
    )
    print(f"pixel_std_mean={metadata['std_rgb'].mean():.3f}")

    plt.figure(figsize=(9, 4.8))
    bars = plt.bar(
        label_counts["class"],
        label_counts["count"],
        color=plt.cm.tab10(np.linspace(0, 1, len(label_counts))),
    )
    for bar, count in zip(bars, label_counts["count"]):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1.5,
            str(count),
            ha="center",
            va="bottom",
            fontsize=9,
        )
    plt.xlabel("Class")
    plt.ylabel("Number of training images")
    plt.title("Long-tailed class distribution (n=378)")
    plt.ylim(0, int(label_counts["count"].max()) * 1.15)
    plt.tight_layout()
    plt.savefig(ASSETS / "class_distribution.png", dpi=180)
    plt.close()

    rng = np.random.default_rng(20261123)
    class_order = classes_df.sort_values("label")["label"].tolist()
    fig, axes = plt.subplots(len(class_order), 6, figsize=(9, 13))
    for row, label in enumerate(class_order):
        subset = train_meta[train_meta["label"] == label]
        selected = subset.iloc[rng.choice(len(subset), size=6, replace=len(subset) < 6)]
        class_name = selected.iloc[0]["class"]
        for col in range(6):
            axis = axes[row, col]
            axis.axis("off")
            if col < min(6, len(selected)):
                p = PACKAGE / "train" / f"{selected.iloc[col]['image_id']}.png"
                axis.imshow(Image.open(p).convert("RGB"))
            if col == 0:
                axis.set_title(f"{label}: {class_name} (n={len(subset)})", loc="left", fontsize=9)
    fig.suptitle("Training examples by class", fontsize=14)
    plt.tight_layout()
    plt.savefig(ASSETS / "train_samples_by_class.png", dpi=180)
    plt.close()

    print(f"saved={ASSETS / 'class_distribution.png'}")
    print(f"saved={ASSETS / 'train_samples_by_class.png'}")


if __name__ == "__main__":
    main()
