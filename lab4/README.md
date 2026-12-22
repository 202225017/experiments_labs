# Experiment 4: Transformer Oil-Temperature Forecasting

This directory contains the source code for Experiment 4 of the data-analysis course. The task predicts the next 96 hourly simulated transformer oil-temperature values from a 168-step known schedule containing six variables. Model selection and final inference follow the original assignment constraints:

- every sample is processed independently;
- only `test_x[i]` is used to predict test sample `i`;
- no test-set mean, variance, nearest-neighbor information, or sample ID is used as a feature;
- all input normalization statistics come from the training set;
- target predictions are restored to the original Celsius scale.

## Final verified result

The final ten-member ensemble obtains **MAE 0.619455** on the fixed 2,200-sample holdout set. The best single model obtains MAE 0.628719.

| Forecast period | Holdout MAE |
|---|---:|
| Overall | **0.619455** |
| Day 1 (hours 1–24) | 0.624619 |
| Day 2 (hours 25–48) | 0.613596 |
| Day 3 (hours 49–72) | 0.620836 |
| Day 4 (hours 73–96) | 0.618769 |

The ensemble is dominated by explicit multi-timescale thermal-state TCNs. Four- and eight-state recurrent heads model different heat-inertia time constants, while a TCN local-residual head captures rapid disturbances. The final non-negative weights were verified by 40 repeated nested half-splits; the multi-state system beat the previous system in all 40 splits.

See [`configs/final_ensemble.json`](configs/final_ensemble.json) for all ten members, weights, checkpoint names, and component validation scores. See [`docs/experiment_summary.md`](docs/experiment_summary.md) for the optimization history and rejected alternatives.

## Repository layout

```text
lab4/
├── README.md
├── requirements.txt
├── .gitignore
├── configs/
│   ├── final_ensemble.json
│   └── final_training.json
├── docs/
│   └── experiment_summary.md
├── scripts/
│   ├── eda.py
│   ├── baseline_ridge.py
│   ├── pooled_ridge.py
│   ├── tcn_model.py
│   ├── gru_model.py
│   ├── transformer_model.py
│   ├── residual_tcn.py
│   ├── generate_base_train.py
│   ├── ensemble_cv.py
│   ├── make_submission.py
│   ├── residual_scan.py
│   ├── dynamic_stack.py
│   ├── dynamic_gate_cv.py
│   └── meta_offset.py
├── tests/
│   └── test_models.py
└── tools/
    ├── verify_environment.py
    └── verify_submission.py
```

The assignment `.npy` files, template CSV, trained checkpoints, intermediate predictions, generated submissions, and course report files are intentionally not committed.

## Required local data

Before running the experiment, place the following original assignment files directly in this `lab4/` directory:

```text
lab4/
├── train_x.npy
├── train_y.npy
├── test_x.npy
└── sample_submission.csv
```

They are ignored by `.gitignore` and should remain local. The code expects these files to be present because it was written for the original course package; no renamed or fabricated replacement data are included.

## Environment

Python 3.12 is recommended.

```bash
cd lab4
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Main versions used in the experiment:

```text
Python       3.12.3
numpy        1.26.4
pandas       2.2.3
scipy        1.13.1
scikit-learn 1.6.1
torch        2.6.0 CPU
```

All experiments can run on CPU. The original machine had 16 logical processors and approximately 16.9 GB RAM.

## Quick verification

Run commands from the `lab4/` directory. The scripts resolve `ROOT` as this directory and write intermediate outputs into `work/`, which is ignored by Git.

```bash
python tools/verify_environment.py
python -m unittest tests/test_models.py -v
```

`verify_environment.py` checks the exact dimensions and finiteness of the local assignment arrays. The unit tests verify mode decoding, thermodynamic feature shape, multi-state TCN output shape, and Transformer output shape without requiring data or checkpoints.

## Main experimental stages

### 1. Data diagnostics

```bash
python scripts/eda.py
```

This runs target statistics, mode diagnostics, correlation scans, and simple baselines. It creates `work/eda_summary.json`, which is not committed.

### 2. Linear and shared-state baselines

```bash
python scripts/baseline_ridge.py
python scripts/pooled_ridge.py 0 1 2
```

`baseline_ridge.py` tests direct multi-output ridge models with progressively richer physical features. `pooled_ridge.py` pools the 96 future hours and uses causal exponential states with half-lives from 1 to 128 hours.

### 3. TCN, GRU, and Transformer models

`tcn_model.py` is the main model implementation. It supports:

- causal or centered context;
- 64–128 channels;
- expanded thermodynamic drivers;
- one or multiple convolutional layers per dilation block;
- optional global mean/max pooling;
- optional local residual head;
- one, four, or eight recurrent thermal states;
- optional pure thermal-state output;
- trajectory-difference auxiliary loss;
- holdout training, low-learning-rate fine-tuning, and `--train-all` final adaptation.

Representative final multi-state training command:

```bash
python scripts/tcn_model.py \
  --epochs 14 --channels 128 --lr 0.0016 \
  --driver-variant 1 --context-mode causal --dropout 0.07 \
  --thermal-head --thermal-states 4 \
  --seed 22026 --tag tcn_multithermal_causal_c128
```

Low-learning-rate continuation:

```bash
python scripts/tcn_model.py \
  --epochs 5 --channels 128 --lr 0.00005 \
  --driver-variant 1 --context-mode causal --dropout 0.07 \
  --thermal-head --thermal-states 4 --reuse-norm \
  --seed 22026 --tag tcn_multithermal_causal_c128_ft \
  --init-checkpoint work/models/tcn_multithermal_causal_c128_best.pt
```

Final adaptation using all 13,673 training labels:

```bash
python scripts/tcn_model.py \
  --train-all --reuse-norm --epochs 3 \
  --channels 128 --lr 0.00003 \
  --driver-variant 1 --context-mode causal --dropout 0.07 \
  --thermal-head --thermal-states 4 \
  --seed 22026 --tag tcn_multithermal_causal_full \
  --init-checkpoint work/models/tcn_multithermal_causal_c128_ft_best.pt
```

The other final TCN configurations are recorded in `configs/final_training.json`. The same script also supports causal/centered 128-channel baselines, global pooling (`--global-pool`), eight states (`--thermal-states 8`), and expanded drivers (`--driver-variant 2`).

GRU and Transformer experiments:

```bash
python scripts/gru_model.py --epochs 8 --hidden 96 --tag gru_h96
python scripts/gru_model.py --epochs 10 --hidden 64 --bidirectional --tag bigru_h64
python scripts/transformer_model.py \
  --epochs 12 --hidden 80 --layers 3 --heads 4 \
  --ff-size 192 --tag transformer_conv_h80
```

These models were retained in early ensembles for their low error correlation, but their final multi-state ensemble weight is zero. Their code remains in the repository because they document real alternatives tested during optimization.

### 4. Residual and stacking experiments

The following scripts preserve the unsuccessful or weakly beneficial analyses described in the report:

```text
residual_scan.py      residual correlation scan
dynamic_stack.py      oracle horizon/mode weight upper bounds
dynamic_gate_cv.py    smooth dynamic-weight nested validation
meta_offset.py        sample-level residual-offset correction
residual_tcn.py       centered residual TCN
generate_base_train.py prediction generation for residual learning
```

They require the checkpoints and intermediate arrays named in their source. They are included for methodological transparency, not required for final inference.

### 5. Ensemble verification and final inference

`ensemble_cv.py` performs 40 repeated half-split nested validations using saved holdout predictions:

```bash
python scripts/ensemble_cv.py
```

`make_submission.py` loads the ten final checkpoint files listed in `configs/final_ensemble.json`, applies the frozen weights sample by sample, preserves the submission template, and writes a UTF-8 CSV:

```bash
python scripts/make_submission.py --output submission.csv
python tools/verify_submission.py --submission submission.csv
```

The expected output is:

```text
3389 rows × 97 columns
325,344 finite prediction values
IDs 0–3388 unchanged
UTF-8 CSV
```

The checkpoint files are large and were intentionally excluded. To rerun final inference, either retrain the exact named models with `tcn_model.py` or place trusted local checkpoints in `work/models/` using the names in `configs/final_ensemble.json`.

## Final ensemble members

| Member | Weight |
|---|---:|
| Causal TCN-C128 seed 1 | 6.1993% |
| Causal TCN-C128 seed 2 | 0.8584% |
| Centered TCN-C128 seed 1 | 0.5931% |
| Centered TCN-C128 seed 2 | 11.9886% |
| Global-pooling TCN | 0.5592% |
| Centered multi-thermal, 4 states | 10.5277% |
| Causal multi-thermal, 4 states | 16.9604% |
| Causal multi-thermal, 8 states | 13.3976% |
| Global-pooling multi-thermal, 8 states | 19.6530% |
| Expanded-driver multi-thermal, 4 states | 19.2625% |

Weights are non-negative and sum to one. The five explicit multi-thermal models account for approximately 79.8% of the final ensemble.

## Data-leakage and evaluation notes

- The 2,200-sample holdout index is fixed by seed 2026 across all development models.
- Full-data adaptation is performed only after architecture, hyperparameters, and ensemble weights are frozen.
- The test set is never used to calculate feature means, variances, quantiles, nearest neighbors, or post-hoc offsets.
- Batch inference is used only for vectorized matrix arithmetic; no hidden state or statistic is exchanged between samples.
- Component checkpoints are selected on holdout MAE. Final full-data checkpoints are not reassigned new validation scores.
- The final report distinguishes holdout MAE 0.619455 from the earlier platform-confirmed test score 0.6351; the final submitted version's platform score has not been invented.

## Notes on files omitted from GitHub

The following local files are deliberately excluded:

- `train_x.npy`, `train_y.npy`, `test_x.npy`, `sample_submission.csv`;
- `*.pt`, `*.pth`, and other trained weights;
- `work/` intermediate predictions and histories;
- generated `submission*.csv`;
- PowerPoint, Word, and other course-report files.

This keeps the repository lightweight and avoids committing course data or large binary artifacts. The report itself can be hosted separately and link to this public repository.

