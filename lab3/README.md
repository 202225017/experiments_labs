# Experiment 3 — Long-Tailed Image Classification

This folder contains the reproducible code for Experiment 3. It is designed
to be placed alongside `lab1/`, `lab2/`, and `lab4/` in one course repository.

The task is to classify 32×32 RGB images into ten classes:

`airplane`, `automobile`, `bird`, `cat`, `deer`, `dog`, `frog`, `horse`,
`ship`, and `truck`.

The training set is intentionally long-tailed (378 images; 8–100 examples per
class), and submissions are evaluated with Macro-F1. The complete experiment
compares V1–V10, progressing from pixel/hand-crafted features and ImageNet
transfer learning to CIFAR-10 same-domain pretraining, balanced fine-tuning,
TTA, multi-model ensembles, and class quotas.

## Repository policy

The repository keeps code and reproducibility documentation only. It excludes:

- course-provided image data and CSV files;
- pretrained model weights and archives;
- model checkpoints, features, logs, predictions, and generated outputs;
- Word, PDF, PowerPoint, and other report artifacts;
- virtual environments, caches, and editor files.

The `.gitignore` enforces these exclusions. Public class names are documented
here rather than committing the course data.

## Directory structure

```text
lab3/
├── .gitignore
├── README.md
├── requirements.txt
├── run_all.py
├── src/
│   ├── __init__.py
│   ├── data_audit.py
│   ├── download_pretrained_models.py
│   ├── experiment_classical.py
│   ├── experiment_transfer.py
│   ├── experiment_finetune.py
│   ├── experiment_ensemble_features.py
│   ├── experiment_dual_backbone.py
│   ├── experiment_tta_and_heads.py
│   ├── experiment_feature_mlp.py
│   ├── final_predict.py
│   ├── experiment_cifar_pretrained.py
│   ├── experiment_cifar_finetune.py
│   └── final_predict_cifar.py
└── student_package/
    └── README.md              # dataset placeholder, actual data is ignored
```

## Environment

The experiment was run with Python 3.12:

- NumPy 1.26.4
- pandas 2.2.3
- scikit-learn 1.6.1
- PyTorch 2.6.0 (CPU)
- TensorFlow 2.19.0 / Keras 3.9.2
- OpenCV, scikit-image, Pillow, SciPy, and matplotlib

Install the pinned dependencies:

```bash
python -m venv .venv

# Windows PowerShell
.venv\Scripts\Activate.ps1

python -m pip install -r requirements.txt
```

On Linux/macOS, activate with `source .venv/bin/activate`.

## Prepare the dataset

Copy the teacher-provided `student_package` contents into `lab3/student_package/`:

```text
student_package/
├── classes.csv
├── sample_submission.csv
├── train.csv
├── train/*.png
└── test/*.png
```

The directory name must remain `student_package` because the experiment
scripts resolve data paths relative to `lab3/`.

## Pretrained weights

Run the downloader whenever the local model cache is empty:

```bash
python src/download_pretrained_models.py
```

It downloads and SHA-256 verifies the CIFAR-10 ResNet20 and ResNet56 weights
from [chenyaofo/pytorch-cifar-models](https://github.com/chenyaofo/pytorch-cifar-models)
into `.hf_models/`.

Keras also downloads ImageNet MobileNetV2/EfficientNetB0 weights on first use.
`run_all.py` sets `KERAS_HOME` to `lab3/.keras`, so the cache stays inside the
ignored experiment directory.

## Reproduce the experiment

The recommended entry point runs all steps in dependency order:

```bash
python run_all.py
```

The sequence is:

1. audit image dimensions, labels, and duplicates;
2. run pixel and HOG/color baselines;
3. extract ImageNet MobileNetV2 and EfficientNetB0 features;
4. train and fine-tune the first-round transfer models;
5. train feature classifiers, TTA variants, and the feature MLP;
6. predict with the first-round V7 ensemble;
7. evaluate CIFAR-10 ResNet20/ResNet56 features and fine-tune ResNet56;
8. fine-tune ResNet20 and two additional ResNet56 random seeds;
9. blend the second-round models and write the final submission.

Individual stages can also be run directly:

```bash
python src/data_audit.py
python src/experiment_classical.py
python src/experiment_transfer.py
python src/experiment_finetune.py
python src/experiment_ensemble_features.py
python src/experiment_dual_backbone.py
python src/experiment_tta_and_heads.py
python src/experiment_feature_mlp.py
python src/final_predict.py
python src/experiment_cifar_pretrained.py
python src/experiment_cifar_finetune.py
python src/experiment_cifar_finetune.py --blocks 3 --checkpoint cifar10_resnet20-4118986f.pt --name cifar20
python src/experiment_cifar_finetune.py --name cifar56_seed2 --seed 20261124
python src/experiment_cifar_finetune.py --name cifar56_seed3 --seed 20261125
python src/final_predict_cifar.py
```

## Generated files

All generated artifacts are written below `outputs/`, which is ignored by Git:

```text
outputs/
├── assets/                  # audit plots and confusion matrices
├── checkpoints/             # fine-tuned fold weights
├── logs/                    # actual JSON/text experiment logs
├── tables/                  # metric summaries
├── *_features.npz           # extracted features
├── *_probabilities.npz      # out-of-fold and test probabilities
├── submission_diagnostics.csv
└── submission.csv           # final 378-row prediction file
```

No report or presentation generation script is included because the GitHub
folder is intended to contain experiment code rather than deliverable
documents.

## Experiment summary

The fixed protocol is stratified five-fold cross-validation with seed
`20261123`. V7 used dual ImageNet features, TTA, a feature MLP, and a
fine-tuned MobileNetV2. V8 switched to same-domain CIFAR-10 ResNet56
pretraining and balanced long-tail fine-tuning. V9 fused same-domain and
cross-domain models. V10 averaged three independent ResNet56 random seeds and
then applied the class-quota post-processing.

All reported validation metrics come from actual run logs. V10 reached
out-of-fold Accuracy `0.8571` and Macro-F1 `0.7377`; V7's teacher-side test
feedback was Macro-F1 `0.4974`. Test labels are never used for training or
manual adjustment.
