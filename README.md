# Data Analysis Experiments

This repository contains code and documentation for four data-analysis experiments.

- [Lab 1](./lab1)
- [Lab 2](./lab2)
- [Lab 3](./lab3)
- [Lab 4](./lab4)

Lab 4 focuses on forecasting the next 96 hourly simulated transformer oil temperatures from a 168-step schedule. Its multi-timescale thermal-state TCN ensemble achieves a holdout MAE of 0.619455.

## Repository structure

```text
lab1/
├── README.md
├── requirements.txt
├── .gitignore
├── titanic_logistic_regression.py
├── titanic_logistic_regression_v2.py
├── titanic_logistic_regression_v3.py
├── titanic_logistic_regression_v4.py
└── data/
    ├── titanic_student_train_polluted.csv
    ├── titanic_student_test_polluted.csv
    └── submit_sample.txt
lab2/
├── data/
│   ├── titanic_student_train_polluted.csv
│   ├── titanic_student_test_polluted.csv
│   └── titanic_teacher_test_ground_truth.csv
├── src/
│   ├── __init__.py
│   ├── data_processing.py
│   ├── experiments.py
│   ├── numpy_neural_network.py
│   └── iterative_experiment.py
├── .gitignore
├── README.md
├── requirements.txt
├── run_experiment.py
└── run_iterative_comparison.py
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
