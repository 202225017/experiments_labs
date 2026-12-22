# 实验一：Titanic 数据处理与逻辑回归

本目录存放实验一的完整可运行代码、原始污染数据和提交格式样例。实验在逻辑回归框架下完成了污染数据清洗、特征工程、BGD / SGD / Mini-batch GD 三种梯度下降实现，以及四轮迭代优化。

## 目录结构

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
```

## 实验内容

1. 对 Pclass、Sex、Age、SibSp、Parch、Fare、Cabin 和 Embarked 中的文本别名、异常值与缺失值进行清洗。
2. 将清洗表与模型输入表分开导出，确保清洗表与原始表保持相同列结构。
3. 从零实现带 L2 正则的逻辑回归，并分别使用 BGD、SGD 和 Mini-batch GD 更新参数。
4. 绘制三种梯度下降的 BCE + L2 损失曲线。
5. 按 `submit_sample.txt` 的格式生成 446 行二分类预测。
6. 保留四轮特征、训练与验证方案的演进，方便比较不同版本。

## 四轮迭代

| 版本 | 特征与策略 | 验证结果 |
|---|---|---|
| v1 | 22 维基线特征，固定阈值 0.50 | 单次 8:2 验证准确率 76.40% |
| v2 | 增加人群指示与交互特征，共 26 维；验证集选择阈值 | 单次 8:2 验证准确率 82.02% |
| v3 | 删除冗余特征，构造人均票价、性别与舱位组合等 21 维特征 | 单次 8:2 验证准确率 84.27% |
| v4 | 18 维特征，5 折折内标准化，三种 GD 概率融合，统一 OOF 阈值 | OOF 准确率 84.49%，训练准确率 85.62% |

测试集不包含真实标签，因此以上数字均为训练集内部验证或 OOF 结果，不代表官方测试准确率。

## 环境

实验使用 Python 3.12.3 运行，主要依赖见 `requirements.txt`：

```text
numpy==1.26.4
pandas==2.2.3
matplotlib==3.9.2
```

创建虚拟环境并安装依赖：

```bash
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell 使用 .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## 运行方式

请按 v1 到 v4 的顺序运行。后续脚本会读取前一轮生成的 `submit_v*.txt`，用于输出与历史版本的预测差异。

```bash
python titanic_logistic_regression.py
python titanic_logistic_regression_v2.py
python titanic_logistic_regression_v3.py
python titanic_logistic_regression_v4.py
```

运行后会在本地生成以下内容：

```text
results_v1_first/
results_v2_improved/
results_v3_pruned/
results_v4_robust/
submit_v1.txt
submit_v2.txt
submit_v3.txt
submit_v4.txt
```

这些文件均由脚本生成，已在 `.gitignore` 中排除，不需要提交到代码仓库。最终测试集预测为 `submit_v4.txt`。

## 数据文件

- `data/titanic_student_train_polluted.csv`：训练集，445 行，包含 `Survived` 标签。
- `data/titanic_student_test_polluted.csv`：测试集，446 行，不包含标签。
- `data/submit_sample.txt`：预测文件格式样例，每行一个 0 或 1。

## 代码说明

- `titanic_logistic_regression.py`：字段清洗、基线特征、`LogisticRegressionGD` 实现、三种梯度下降及损失曲线。
- `titanic_logistic_regression_v2.py`：增加年龄、家庭和交互特征，并改为验证集阈值选择。
- `titanic_logistic_regression_v3.py`：删除低贡献与冗余特征，增加人均票价及关键乘客角色特征。
- `titanic_logistic_regression_v4.py`：5 折 OOF 评估、折内标准化、三种 GD 概率融合和统一阈值预测。

实验报告与演示文稿保存在代码仓库之外的单独报告文档中。
