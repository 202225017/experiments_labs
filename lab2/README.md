# Lab 2：Titanic 存活预测（KNN 与 NumPy 神经网络）

本目录是数据分析方法课程实验二的独立代码包。实验使用一份含污染的 Titanic 训练集、
测试集和教师标签，完成逐列审计、缺失与异常值处理、统一特征工程、KNN 实验和完全手写的
NumPy 神经网络实验。

## 目录结构

```text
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
```

## 文件说明

- `run_experiment.py`：实验二正式实验入口。完成逐列审计、共享预处理、KNN 四组 `k`、
  ANN 四组学习率、真实计时、Loss 曲线、预测与运行日志。
- `src/data_processing.py`：集中定义污染规则、缺失填补、类别编码、标准化，以及仅由训练集
  拟合预处理器的方法。
- `src/experiments.py`：固定参数 KNN 与四个学习率 ANN 的实验循环。
- `src/numpy_neural_network.py`：NumPy 手写 ReLU、Sigmoid、BCE、反向传播和全批量梯度下降。
- `run_iterative_comparison.py`：可选的训练集分层 5 折交叉验证实验，用于复核和改进实验二。
  它不改变正式实验题目规定的四组 `k` 和四组学习率。
- `src/iterative_experiment.py`：可选对比实验使用的特征版本、通用单隐层网络、GD/Adam 和
  分类指标。

Word、PDF、PowerPoint、报告生成脚本和报告图片不放在代码仓库中；它们属于课程报告交付物，
不是运行本实验所必需的代码。运行输出目录由 `.gitignore` 排除，执行脚本后会自动重建。

## 数据与污染规则

- 训练集：445 行 × 9 列，包含 `Survived` 标签。
- 测试集：446 行 × 8 列，不包含标签。
- 教师标签：446 行 × 1 列，仅在所有模型测试预测完成后读取并评价。
- 不删除重复样本，也不合并“相同特征、不同标签”的训练记录。
- 所有类别众数、数值中位数、年龄分组中位数、标准化均值和标准差均只由训练数据拟合。
- 测试数据与教师标签不参与任何模型拟合或特征选择。

正式特征由 4 个标准化数值特征、1 个 `IsAlone` 二元特征和 4 组 One-Hot 类别特征组成，
最终共 22 维。KNN 与 ANN 使用同一个由训练集拟合的预处理器和同一份特征矩阵。

## 环境与安装

已验证环境为 Python 3.12.3，依赖版本记录在 `requirements.txt`。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## 运行正式实验

```powershell
python run_experiment.py
```

脚本会在 `outputs/` 中生成：

- `knn_results.csv`、`knn_timing_runs.csv`、`knn_predictions.csv`；
- `ann_results.csv`、`ann_loss_history.csv`、`ann_predictions.csv`；
- `data_audit.csv`、`duplicate_audit.json`、`preprocessing_metadata.json`；
- `shared_feature_matrices.npz`、四组 ANN 最终权重；
- `figures/`、`environment.json`、`environment.txt` 和 `run_log.txt`。

## 运行可选迭代对比

```powershell
python run_iterative_comparison.py
```

该脚本使用固定随机种子 42，在训练集内部进行分层 5 折交叉验证，再对测试集评价。真实结果
会写入 `outputs/iterative_comparison/`。所有测试预测生成后才读取教师标签。

## 复现性说明

- 随机种子固定为 42。
- ANN 四组学习率使用同一组初始参数。
- KNN 每组预热一次，再对完整 446 行批量预测计时 30 次，记录中位数和全部原始运行时间。
- ANN 保存每个 epoch 的原始 Binary Cross-Entropy，不进行曲线平滑。
- 输入文件的 SHA-256、Python 版本、依赖版本、运行命令和输出指标会写入
  `outputs/environment.json` 与 `outputs/run_log.txt`。
