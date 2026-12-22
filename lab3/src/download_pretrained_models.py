"""Download the CIFAR-10 ResNet weights used by Experiment 3.

The weights are intentionally not committed to Git. The downloader verifies
their SHA-256 hashes and stores them in the ignored ``.hf_models`` directory.
ImageNet MobileNetV2/EfficientNetB0 weights are downloaded separately by
Keras the first time ``experiment_transfer.py`` and
``experiment_dual_backbone.py`` are run.
"""

from __future__ import annotations

import hashlib
import shutil
import sys
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / ".hf_models"

MODELS = {
    "cifar10_resnet20-4118986f.pt": {
        "url": (
            "https://github.com/chenyaofo/pytorch-cifar-models/releases/"
            "download/resnet/cifar10_resnet20-4118986f.pt"
        ),
        "sha256": "4118986f0df73003d572b0e397f0ac7b3f60af1f31aff3d2da164536e36f6ec8",
    },
    "cifar10_resnet56-187c023a.pt": {
        "url": (
            "https://github.com/chenyaofo/pytorch-cifar-models/releases/"
            "download/resnet/cifar10_resnet56-187c023a.pt"
        ),
        "sha256": "187c023aee0c9cf3093a682d9447a538cbaf5489f7ae78a7df4edf2246ce380b",
    },
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(name: str, url: str, expected_sha256: str) -> None:
    destination = MODEL_DIR / name
    if destination.exists() and sha256(destination) == expected_sha256:
        print(f"[ok] {name}")
        return

    temporary = destination.with_suffix(destination.suffix + ".part")
    temporary.unlink(missing_ok=True)
    print(f"[download] {name}")
    request = urllib.request.Request(url, headers={"User-Agent": "lab3-reproducibility"})
    with urllib.request.urlopen(request, timeout=120) as response, temporary.open("wb") as output:
        shutil.copyfileobj(response, output)

    actual = sha256(temporary)
    if actual != expected_sha256:
        temporary.unlink(missing_ok=True)
        raise RuntimeError(
            f"SHA-256 mismatch for {name}: expected {expected_sha256}, got {actual}"
        )
    temporary.replace(destination)
    print(f"[verified] {name}")


def main() -> int:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    try:
        for name, metadata in MODELS.items():
            download(name, metadata["url"], metadata["sha256"])
    except Exception as error:
        print(f"Download failed: {error}", file=sys.stderr)
        print(
            "Check network access or place the two checkpoint files manually in "
            f"{MODEL_DIR}.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
