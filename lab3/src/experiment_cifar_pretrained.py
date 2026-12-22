from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiment_ensemble_features import quota_predict


ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "student_package"
OUT = ROOT / "outputs"
LOGS = OUT / "logs"
ASSETS = OUT / "assets"
MODELS = ROOT / ".hf_models"
SEED = 20261123
MEAN = np.asarray([0.4914, 0.4822, 0.4465], dtype=np.float32)
STD = np.asarray([0.2023, 0.1994, 0.2010], dtype=np.float32)
torch.manual_seed(SEED)
np.random.seed(SEED)
torch.set_num_threads(12)


class BasicBlock(torch.nn.Module):
    def __init__(self, input_channels: int, output_channels: int, stride: int):
        super().__init__()
        self.conv1 = torch.nn.Conv2d(
            input_channels, output_channels, 3, stride=stride, padding=1, bias=False
        )
        self.bn1 = torch.nn.BatchNorm2d(output_channels)
        self.conv2 = torch.nn.Conv2d(
            output_channels, output_channels, 3, stride=1, padding=1, bias=False
        )
        self.bn2 = torch.nn.BatchNorm2d(output_channels)
        self.stride = stride
        self.in_channels = input_channels
        self.out_channels = output_channels

    def shortcut(self, x):
        if self.stride != 1:
            x = torch.nn.functional.avg_pool2d(x, kernel_size=2, stride=2)
        if self.in_channels != self.out_channels:
            pad = (self.out_channels - self.in_channels) // 2
            x = torch.nn.functional.pad(x, (0, 0, 0, 0, pad, pad))
        return x

    def forward(self, x):
        residual = self.shortcut(x)
        out = torch.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return torch.relu(out + residual)


class CifarResNet(torch.nn.Module):
    def __init__(self, blocks_per_stage: int):
        super().__init__()
        self.conv1 = torch.nn.Conv2d(3, 16, 3, stride=1, padding=1, bias=False)
        self.bn1 = torch.nn.BatchNorm2d(16)
        channels = [16, 32, 64]
        for stage_index, channel in enumerate(channels):
            input_channels = 16 if stage_index == 0 else channels[stage_index - 1]
            blocks = []
            for block_index in range(blocks_per_stage):
                stride = 2 if stage_index > 0 and block_index == 0 else 1
                in_ch = input_channels if block_index == 0 else channel
                blocks.append(BasicBlock(in_ch, channel, stride))
            setattr(self, f"stage{stage_index + 1}", torch.nn.Sequential(*blocks))
        self.linear = torch.nn.Linear(64, 10)

    def features(self, x):
        x = torch.relu(self.bn1(self.conv1(x)))
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = torch.nn.functional.adaptive_avg_pool2d(x, 1).flatten(1)
        return x

    def forward(self, x):
        return self.linear(self.features(x))


class OfficialBasicBlock(torch.nn.Module):
    expansion = 1

    def __init__(self, input_channels, output_channels, stride=1, downsample=None):
        super().__init__()
        self.conv1 = torch.nn.Conv2d(
            input_channels,
            output_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
        )
        self.bn1 = torch.nn.BatchNorm2d(output_channels)
        self.conv2 = torch.nn.Conv2d(
            output_channels,
            output_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
        self.bn2 = torch.nn.BatchNorm2d(output_channels)
        self.downsample = downsample

    def forward(self, x):
        identity = x
        out = torch.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        return torch.relu(out + identity)


class OfficialCifarResNet(torch.nn.Module):
    def __init__(self, blocks_per_stage):
        super().__init__()
        self.inplanes = 16
        self.conv1 = torch.nn.Conv2d(3, 16, 3, padding=1, bias=False)
        self.bn1 = torch.nn.BatchNorm2d(16)
        self.layer1 = self._make_layer(16, blocks_per_stage, 1)
        self.layer2 = self._make_layer(32, blocks_per_stage, 2)
        self.layer3 = self._make_layer(64, blocks_per_stage, 2)
        self.fc = torch.nn.Linear(64, 10)

    def _make_layer(self, planes, blocks, stride):
        downsample = None
        if stride != 1 or self.inplanes != planes:
            downsample = torch.nn.Sequential(
                torch.nn.Conv2d(
                    self.inplanes, planes, kernel_size=1, stride=stride, bias=False
                ),
                torch.nn.BatchNorm2d(planes),
            )
        layers = [OfficialBasicBlock(self.inplanes, planes, stride, downsample)]
        self.inplanes = planes
        for _ in range(1, blocks):
            layers.append(OfficialBasicBlock(self.inplanes, planes))
        return torch.nn.Sequential(*layers)

    def features(self, x):
        x = torch.relu(self.bn1(self.conv1(x)))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        return torch.nn.functional.adaptive_avg_pool2d(x, 1).flatten(1)

    def forward(self, x):
        return self.fc(self.features(x))


def load_images(ids: list[str], split: str) -> np.ndarray:
    images = []
    for image_id in ids:
        with Image.open(PACKAGE / split / f"{image_id}.png") as image:
            images.append(np.asarray(image.convert("RGB"), dtype=np.uint8))
    return np.stack(images)


def preprocess(images: np.ndarray) -> torch.Tensor:
    values = images.astype(np.float32) / 255.0
    values = (values - MEAN) / STD
    return torch.from_numpy(values.transpose(0, 3, 1, 2)).float()


def tta_views(images: np.ndarray) -> list[np.ndarray]:
    original = images.astype(np.float32)
    flipped = np.ascontiguousarray(original[:, :, ::-1])
    translated = np.stack(
        [
            cv2.warpAffine(
                image,
                np.array([[1, 0, 2], [0, 1, -2]], dtype=np.float32),
                (32, 32),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REFLECT_101,
            )
            for image in original
        ]
    )
    rotated = np.stack(
        [
            cv2.warpAffine(
                image,
                cv2.getRotationMatrix2D((16, 16), 5.0, 1.0),
                (32, 32),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REFLECT_101,
            )
            for image in original
        ]
    )
    return [
        np.clip(original, 0, 255),
        np.clip(flipped, 0, 255),
        np.clip(translated, 0, 255),
        np.clip(rotated, 0, 255),
    ]


@torch.no_grad()
def predict_tta(model, images: np.ndarray, batch_size: int = 256):
    model.eval()
    probabilities = []
    for view in tta_views(images):
        view_probabilities = []
        for start in range(0, len(view), batch_size):
            logits = model(preprocess(view[start : start + batch_size]))
            view_probabilities.append(torch.softmax(logits, dim=1).numpy())
        probabilities.append(np.concatenate(view_probabilities, axis=0))
    return np.mean(probabilities, axis=0)


@torch.no_grad()
def extract_features(model, images: np.ndarray, batch_size: int = 256) -> np.ndarray:
    model.eval()
    values = []
    for start in range(0, len(images), batch_size):
        values.append(model.features(preprocess(images[start : start + batch_size])).numpy())
    return np.concatenate(values, axis=0).astype(np.float32)


def save_confusion(labels, prediction, name):
    cm = confusion_matrix(labels, prediction, labels=list(range(10)))
    fig, axis = plt.subplots(figsize=(7.2, 6.2))
    image = axis.imshow(cm, cmap="Blues")
    fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    axis.set(
        xticks=np.arange(10),
        yticks=np.arange(10),
        xlabel="Predicted label",
        ylabel="True label",
        title=f"{name} confusion matrix (Macro-F1={f1_score(labels, prediction, average='macro'):.4f})",
    )
    for row in range(10):
        for col in range(10):
            axis.text(
                col,
                row,
                str(cm[row, col]),
                ha="center",
                va="center",
                color="white" if cm[row, col] > cm.max() / 2 else "black",
                fontsize=8,
            )
    plt.tight_layout()
    plt.savefig(ASSETS / f"confusion_{name}.png", dpi=180)
    plt.close()


if __name__ == "__main__":
    LOGS.mkdir(parents=True, exist_ok=True)
    train_df = pd.read_csv(PACKAGE / "train.csv", dtype={"image_id": str})
    submission_template = pd.read_csv(
        PACKAGE / "sample_submission.csv", dtype={"image_id": str}
    )
    labels = train_df["label"].to_numpy(dtype=int)
    train_images = load_images(train_df["image_id"].tolist(), "train")
    test_images = load_images(submission_template["image_id"].tolist(), "test")
    quotas = np.bincount(labels, minlength=10).tolist()

    results = []
    probability_bank = {}
    for name, blocks, checkpoint_name in [
        ("cifar_resnet20", 3, "cifar10_resnet20-4118986f.pt"),
        ("cifar_resnet56", 9, "cifar10_resnet56-187c023a.pt"),
    ]:
        started = time.perf_counter()
        model = OfficialCifarResNet(blocks)
        state_dict = torch.load(MODELS / checkpoint_name, map_location="cpu")
        model.load_state_dict(state_dict)
        load_seconds = time.perf_counter() - started
        print(f"{name} weights_loaded in {load_seconds:.2f}s")

        train_probability = predict_tta(model, train_images)
        test_probability = predict_tta(model, test_images)
        raw_train_prediction = train_probability.argmax(axis=1)
        quota_train_prediction = quota_predict(train_probability, quotas)
        raw_test_prediction = test_probability.argmax(axis=1)
        result = {
            "model": name,
            "train_accuracy": float(accuracy_score(labels, raw_train_prediction)),
            "train_macro_f1": float(
                f1_score(labels, raw_train_prediction, average="macro")
            ),
            "train_quota_accuracy": float(accuracy_score(labels, quota_train_prediction)),
            "train_quota_macro_f1": float(
                f1_score(labels, quota_train_prediction, average="macro")
            ),
            "test_prediction_counts": np.bincount(raw_test_prediction, minlength=10).tolist(),
            "classification_report": classification_report(
                labels,
                raw_train_prediction,
                labels=list(range(10)),
                output_dict=True,
                zero_division=0,
            ),
        }
        print(json.dumps(result, ensure_ascii=False, indent=2))
        results.append(result)
        probability_bank[f"{name}_train"] = train_probability
        probability_bank[f"{name}_test"] = test_probability
        save_confusion(labels, raw_train_prediction, name)

        train_features = extract_features(model, train_images)
        test_features = extract_features(model, test_images)
        splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
        oof_probability = np.zeros((len(labels), 10), dtype=np.float32)
        fold_test_probability = []
        for fold, (fit_idx, valid_idx) in enumerate(
            splitter.split(train_features, labels), 1
        ):
            classifier = make_pipeline(
                StandardScaler(),
                LogisticRegression(
                    C=0.3,
                    class_weight="balanced",
                    max_iter=2000,
                    random_state=SEED,
                ),
            )
            classifier.fit(train_features[fit_idx], labels[fit_idx])
            oof_probability[valid_idx] = classifier.predict_proba(train_features[valid_idx])
            fold_test_probability.append(classifier.predict_proba(test_features))
        linear_test_probability = np.mean(fold_test_probability, axis=0)
        linear_oof_prediction = oof_probability.argmax(axis=1)
        linear_quota_prediction = quota_predict(oof_probability, quotas)
        linear_result = {
            "model": f"{name}_linear_probe",
            "oof_accuracy": float(accuracy_score(labels, linear_oof_prediction)),
            "oof_macro_f1": float(
                f1_score(labels, linear_oof_prediction, average="macro")
            ),
            "oof_quota_accuracy": float(
                accuracy_score(labels, linear_quota_prediction)
            ),
            "oof_quota_macro_f1": float(
                f1_score(labels, linear_quota_prediction, average="macro")
            ),
            "test_prediction_counts": np.bincount(
                linear_test_probability.argmax(axis=1), minlength=10
            ).tolist(),
        }
        print(json.dumps(linear_result, ensure_ascii=False, indent=2))
        results.append(linear_result)
        probability_bank[f"{name}_linear_train"] = oof_probability
        probability_bank[f"{name}_linear_test"] = linear_test_probability

    # Evaluate probability ensembles on the supplied data.
    for members in [
        ["cifar_resnet20_train", "cifar_resnet56_train"],
        ["cifar_resnet20_train", "cifar_resnet56_train", "cifar_resnet20_linear_train"],
        [
            "cifar_resnet20_train",
            "cifar_resnet56_train",
            "cifar_resnet20_linear_train",
            "cifar_resnet56_linear_train",
        ],
    ]:
        names = [member.removesuffix("_train") for member in members]
        ensemble_train = np.mean([probability_bank[m] for m in members], axis=0)
        ensemble_test = np.mean(
            [probability_bank[f"{name}_test"] for name in names], axis=0
        )
        raw = ensemble_train.argmax(axis=1)
        quota = quota_predict(ensemble_train, quotas)
        result = {
            "model": "ensemble_" + "_".join(names),
            "train_accuracy": float(accuracy_score(labels, raw)),
            "train_macro_f1": float(f1_score(labels, raw, average="macro")),
            "train_quota_accuracy": float(accuracy_score(labels, quota)),
            "train_quota_macro_f1": float(
                f1_score(labels, quota, average="macro")
            ),
            "test_prediction_counts": np.bincount(
                ensemble_test.argmax(axis=1), minlength=10
            ).tolist(),
        }
        results.append(result)
        probability_bank[f"ensemble_{'_'.join(names)}_train"] = ensemble_train
        probability_bank[f"ensemble_{'_'.join(names)}_test"] = ensemble_test
        print(json.dumps(result, ensure_ascii=False, indent=2))

    np.savez_compressed(
        OUT / "cifar_pretrained_probabilities.npz",
        labels=labels,
        **probability_bank,
    )
    (LOGS / "cifar_pretrained_results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    summary = pd.DataFrame(
        [
            {
                "model": result["model"],
                "train_accuracy": result.get("train_accuracy", result.get("oof_accuracy")),
                "train_macro_f1": result.get("train_macro_f1", result.get("oof_macro_f1")),
                "quota_accuracy": result.get(
                    "train_quota_accuracy", result.get("oof_quota_accuracy")
                ),
                "quota_macro_f1": result.get(
                    "train_quota_macro_f1", result.get("oof_quota_macro_f1")
                ),
            }
            for result in results
        ]
    ).sort_values("macro_f1" if "macro_f1" in pd.DataFrame(results) else "quota_macro_f1", ascending=False)
    summary.to_csv(OUT / "cifar_pretrained_summary.csv", index=False)
    print("SUMMARY")
    print(summary.to_string(index=False))
