# -*- coding: utf-8 -*-
"""
泰坦尼克号存活预测 —— 逻辑回归（BGD / SGD / Mini-batch GD）
---------------------------------------------------------
实验一 / v1 基线：
数据清洗 → 导出清洗表 → 三种梯度下降训练 → 损失曲线 → 测试集预测

输入：data/titanic_student_*_polluted.csv
输出：results_v1_first/ 与 submit_v1.txt
"""

import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# 工作目录（脚本所在目录）
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUT_DIR = BASE_DIR / "results_v1_first"
OUT_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_PATH = DATA_DIR / "titanic_student_train_polluted.csv"
TEST_PATH = DATA_DIR / "titanic_student_test_polluted.csv"
CLEAN_TRAIN_PATH = OUT_DIR / "titanic_student_train_cleaned.csv"
CLEAN_TEST_PATH = OUT_DIR / "titanic_student_test_cleaned.csv"
MODEL_TRAIN_PATH = OUT_DIR / "titanic_model_ready_train.csv"
MODEL_TEST_PATH = OUT_DIR / "titanic_model_ready_test.csv"
SUBMIT_PATH = BASE_DIR / "submit_v1.txt"
LOSS_CURVE_PATH = OUT_DIR / "loss_curves.png"
LOSS_CSV_PATH = OUT_DIR / "loss_history.csv"

# 设置中文字体（Windows 常见字体；找不到时回退默认）
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


# =============================================================================
# 第一部分：数据清洗工具函数
# =============================================================================

def clean_pclass(series: pd.Series) -> pd.Series:
    """清洗船舱等级 Pclass：统一文本别名，剔除非法取值。"""
    mapping = {
        "1": 1, "2": 2, "3": 3,
        "first": 1, "second": 2, "third": 3,
        "1st": 1, "2nd": 2, "3rd": 3,
    }
    out = series.astype(str).str.strip().str.lower().map(mapping)
    # 无法映射的（如 0、4）记为缺失，后续用众数填补
    return out


def clean_sex(series: pd.Series) -> pd.Series:
    """清洗性别 Sex：统一大小写、空格及同义词。"""
    s = series.astype(str).str.strip().str.lower()
    male_set = {"male", "m", "man"}
    female_set = {"female", "f", "woman"}
    out = s.map(lambda x: "male" if x in male_set else ("female" if x in female_set else np.nan))
    return out


def clean_embarked(series: pd.Series) -> pd.Series:
    """清洗登船港口 Embarked：统一别名，非法码（如 X）置空。"""
    s = series.astype(str).str.strip().str.lower()
    mapping = {
        "s": "S", "southampton": "S",
        "c": "C", "cherbourg": "C",
        "q": "Q", "queenstown": "Q",
        "nan": np.nan, "none": np.nan, "x": np.nan, "": np.nan,
    }
    return s.map(lambda x: mapping.get(x, np.nan))


def clean_age(series: pd.Series) -> pd.Series:
    """清洗年龄：负值、超大异常值（如 150、999）视为缺失。"""
    age = pd.to_numeric(series, errors="coerce")
    # 合理人类年龄上界取 80；婴儿可有小数（如 0.42）
    invalid = (age < 0) | (age > 80)
    age = age.mask(invalid)
    return age


def clean_fare(series: pd.Series) -> pd.Series:
    """清洗票价：负值、极端哨兵值（如 9999）视为缺失。"""
    fare = pd.to_numeric(series, errors="coerce")
    # Titanic 历史最高票价约 512；超过 600 视为污染
    invalid = (fare < 0) | (fare > 600)
    fare = fare.mask(invalid)
    return fare


def clean_sibsp(series: pd.Series) -> pd.Series:
    """清洗兄弟姐妹/配偶数：负数与离谱大值视为缺失。"""
    v = pd.to_numeric(series, errors="coerce")
    invalid = (v < 0) | (v > 8)  # 原数据合理范围约 0–8
    return v.mask(invalid)


def clean_parch(series: pd.Series) -> pd.Series:
    """清洗父母/子女数：负数与离谱大值视为缺失。"""
    v = pd.to_numeric(series, errors="coerce")
    invalid = (v < 0) | (v > 6)  # 原数据合理范围约 0–6
    return v.mask(invalid)


def extract_cabin_deck(series: pd.Series) -> pd.Series:
    """从 Cabin 提取甲板字母；缺失记为 'Unknown'。"""
    s = series.astype(str).str.strip()
    s = s.replace({"nan": np.nan, "None": np.nan, "": np.nan})
    deck = s.str[0].str.upper()
    deck = deck.where(deck.str.match(r"[A-Z]", na=False), np.nan)
    return deck.fillna("Unknown")


def clean_with_train_stats(train_raw: pd.DataFrame, test_raw: pd.DataFrame):
    """
    先清洗训练集，再用训练集统计量填补测试集，避免数据泄漏。
    返回清洗后的 train/test（同格式）以及用于建模的中间信息。
    """
    # 字段级清洗（未填补）
    def field_clean(df, is_train):
        tmp = pd.DataFrame(index=df.index)
        if is_train:
            tmp["Survived"] = df["Survived"].astype(int)
        tmp["Pclass"] = clean_pclass(df["Pclass"])
        tmp["Sex"] = clean_sex(df["Sex"])
        tmp["Age"] = clean_age(df["Age"])
        tmp["SibSp"] = clean_sibsp(df["SibSp"])
        tmp["Parch"] = clean_parch(df["Parch"])
        tmp["Fare"] = clean_fare(df["Fare"])
        cabin_raw = df["Cabin"].astype(str).str.strip()
        cabin_raw = cabin_raw.replace({"nan": np.nan, "None": np.nan, "": np.nan})
        tmp["Cabin"] = cabin_raw
        tmp["Embarked"] = clean_embarked(df["Embarked"])
        return tmp

    tr = field_clean(train_raw, True)
    te = field_clean(test_raw, False)

    # 用训练集统计量
    pclass_mode = int(tr["Pclass"].mode(dropna=True).iloc[0])
    sex_mode = tr["Sex"].mode(dropna=True).iloc[0]
    emb_mode = tr["Embarked"].mode(dropna=True).iloc[0]
    sibsp_med = tr["SibSp"].median()
    parch_med = tr["Parch"].median()
    age_global_med = tr["Age"].median()
    fare_global_med = tr["Fare"].median()

    age_group_med = tr.groupby(["Pclass", "Sex"])["Age"].median()
    fare_group_med = tr.groupby("Pclass")["Fare"].median()

    def impute(df):
        df = df.copy()
        df["Pclass"] = df["Pclass"].fillna(pclass_mode).astype(int)
        df["Sex"] = df["Sex"].fillna(sex_mode)
        df["Embarked"] = df["Embarked"].fillna(emb_mode)
        df["SibSp"] = df["SibSp"].fillna(sibsp_med).astype(int)
        df["Parch"] = df["Parch"].fillna(parch_med).astype(int)

        def fill_age(row):
            if pd.notna(row["Age"]):
                return row["Age"]
            key = (row["Pclass"], row["Sex"])
            if key in age_group_med.index and pd.notna(age_group_med.loc[key]):
                return age_group_med.loc[key]
            return age_global_med

        def fill_fare(row):
            if pd.notna(row["Fare"]):
                return row["Fare"]
            key = row["Pclass"]
            if key in fare_group_med.index and pd.notna(fare_group_med.loc[key]):
                return fare_group_med.loc[key]
            return fare_global_med

        df["Age"] = df.apply(fill_age, axis=1)
        df["Fare"] = df.apply(fill_fare, axis=1)
        return df

    tr = impute(tr)
    te = impute(te)

    cols_tr = ["Survived", "Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Cabin", "Embarked"]
    cols_te = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Cabin", "Embarked"]
    return tr[cols_tr], te[cols_te]


# =============================================================================
# 第二部分：特征工程（建模用数值矩阵）
# =============================================================================

def build_features(train_clean: pd.DataFrame, test_clean: pd.DataFrame):
    """
    从清洗后的同格式表格构建模型特征：
    - 类别编码 / One-Hot
    - 派生特征 FamilySize、IsAlone、HasCabin、Deck、FareLog
    - Z-score 标准化（仅用训练集均值方差）
    """
    def fe(df):
        x = pd.DataFrame(index=df.index)
        x["Pclass"] = df["Pclass"].astype(float)
        x["Sex"] = (df["Sex"] == "male").astype(float)  # male=1, female=0
        x["Age"] = df["Age"].astype(float)
        x["SibSp"] = df["SibSp"].astype(float)
        x["Parch"] = df["Parch"].astype(float)
        x["Fare"] = df["Fare"].astype(float)
        x["FareLog"] = np.log1p(df["Fare"].astype(float))  # 票价右偏，取 log1p
        x["FamilySize"] = df["SibSp"] + df["Parch"] + 1
        x["IsAlone"] = (x["FamilySize"] == 1).astype(float)
        x["HasCabin"] = df["Cabin"].notna().astype(float)
        # 甲板 one-hot（Unknown / A–G / T）
        deck = extract_cabin_deck(df["Cabin"])
        for d in ["A", "B", "C", "D", "E", "F", "G", "T", "Unknown"]:
            x[f"Deck_{d}"] = (deck == d).astype(float)
        # 港口 one-hot
        for e in ["C", "Q", "S"]:
            x[f"Emb_{e}"] = (df["Embarked"] == e).astype(float)
        return x

    X_train = fe(train_clean)
    X_test = fe(test_clean)

    # 标准化连续特征（用训练集统计量）
    cont_cols = ["Age", "Fare", "FareLog", "SibSp", "Parch", "FamilySize", "Pclass"]
    means = X_train[cont_cols].mean()
    stds = X_train[cont_cols].std().replace(0, 1.0)
    X_train[cont_cols] = (X_train[cont_cols] - means) / stds
    X_test[cont_cols] = (X_test[cont_cols] - means) / stds

    y = train_clean["Survived"].astype(float).values
    # 同时返回 DataFrame，便于导出“直接进模型”的数值表
    return (
        X_train.values.astype(float),
        y,
        X_test.values.astype(float),
        list(X_train.columns),
        X_train,
        X_test,
    )


# =============================================================================
# 第三部分：逻辑回归 + 三种梯度下降
# =============================================================================

def sigmoid(z):
    """Sigmoid，数值稳定裁剪。"""
    z = np.clip(z, -500, 500)
    return 1.0 / (1.0 + np.exp(-z))


def binary_cross_entropy(y_true, y_prob, eps=1e-12):
    """二分类交叉熵损失。"""
    y_prob = np.clip(y_prob, eps, 1 - eps)
    return -np.mean(y_true * np.log(y_prob) + (1 - y_true) * np.log(1 - y_prob))


class LogisticRegressionGD:
    """
    自实现逻辑回归，支持：
    - BGD：批量梯度下降
    - SGD：随机梯度下降
    - Mini-batch：小批量梯度下降
    """

    def __init__(self, lr=0.1, n_epochs=300, batch_size=32, l2=1e-4, seed=42):
        self.lr = lr
        self.n_epochs = n_epochs
        self.batch_size = batch_size
        self.l2 = l2
        self.seed = seed
        self.w = None  # 权重（含偏置，偏置在增广后的最后一维）
        self.loss_history = []

    def _add_bias(self, X):
        """特征矩阵右侧拼接 1，作为偏置项。"""
        return np.hstack([X, np.ones((X.shape[0], 1))])

    def _loss(self, Xb, y):
        prob = sigmoid(Xb @ self.w)
        # L2 不惩罚偏置
        reg = 0.5 * self.l2 * np.sum(self.w[:-1] ** 2)
        return binary_cross_entropy(y, prob) + reg

    def _grad(self, Xb, y):
        n = Xb.shape[0]
        prob = sigmoid(Xb @ self.w)
        grad = (Xb.T @ (prob - y)) / n
        grad_reg = self.l2 * self.w
        grad_reg[-1] = 0.0  # 偏置不加 L2
        return grad + grad_reg

    def fit(self, X, y, method="bgd"):
        """
        method: 'bgd' | 'sgd' | 'mini_batch'
        返回 self，loss 记录在 self.loss_history
        """
        rng = np.random.default_rng(self.seed)
        Xb = self._add_bias(X)
        n, d = Xb.shape
        self.w = rng.normal(0, 0.01, size=d)
        self.loss_history = []

        method = method.lower()
        for epoch in range(self.n_epochs):
            if method == "bgd":
                # 批量：每轮用全部样本算一次梯度
                g = self._grad(Xb, y)
                self.w -= self.lr * g

            elif method == "sgd":
                # 随机：每轮打乱后逐样本更新
                idx = rng.permutation(n)
                for i in idx:
                    xi = Xb[i:i + 1]
                    yi = y[i:i + 1]
                    g = self._grad(xi, yi)
                    self.w -= self.lr * g

            elif method in ("mini_batch", "minibatch", "mini-batch"):
                # 小批量：每轮打乱后按 batch 更新
                idx = rng.permutation(n)
                for start in range(0, n, self.batch_size):
                    batch = idx[start:start + self.batch_size]
                    g = self._grad(Xb[batch], y[batch])
                    self.w -= self.lr * g
            else:
                raise ValueError(f"未知 method: {method}")

            # 每个 epoch 结束后记录全训练集损失
            self.loss_history.append(self._loss(Xb, y))

        return self

    def predict_proba(self, X):
        Xb = self._add_bias(X)
        return sigmoid(Xb @ self.w)

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X) >= threshold).astype(int)


def accuracy(y_true, y_pred):
    return float(np.mean(y_true == y_pred))


# =============================================================================
# 第四部分：主流程
# =============================================================================

def plot_loss_curves(histories: dict, save_path: Path):
    """绘制三种梯度下降的损失下降曲线。"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    # 左：完整曲线
    ax = axes[0]
    for name, hist in histories.items():
        ax.plot(hist, label=name, linewidth=1.5)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss (BCE + L2)")
    ax.set_title("三种梯度下降的损失下降曲线")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 右：前若干 epoch 放大，便于观察早期下降
    ax2 = axes[1]
    zoom = min(80, min(len(h) for h in histories.values()))
    for name, hist in histories.items():
        ax2.plot(range(zoom), hist[:zoom], label=name, linewidth=1.5)
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss (BCE + L2)")
    ax2.set_title(f"损失曲线局部放大（前 {zoom} 轮）")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[保存] 损失曲线 -> {save_path}")


def main():
    print("=" * 60)
    print("1. 读取污染数据")
    print("=" * 60)
    train_raw = pd.read_csv(TRAIN_PATH)
    test_raw = pd.read_csv(TEST_PATH)
    print(f"训练集: {train_raw.shape}, 测试集: {test_raw.shape}")

    print("\n" + "=" * 60)
    print("2. 数据清洗（污染项处理 + 缺失填补）")
    print("=" * 60)
    train_clean, test_clean = clean_with_train_stats(train_raw, test_raw)

    # 导出与原始同格式的清洗表
    train_clean.to_csv(CLEAN_TRAIN_PATH, index=False)
    test_clean.to_csv(CLEAN_TEST_PATH, index=False)
    print(f"[保存] 清洗训练集 -> {CLEAN_TRAIN_PATH}")
    print(f"[保存] 清洗测试集 -> {CLEAN_TEST_PATH}")
    print("清洗后训练集样例：")
    print(train_clean.head(8).to_string(index=False))

    print("\n" + "=" * 60)
    print("3. 特征工程 + 标准化（直接进入逻辑回归的数值表）")
    print("=" * 60)
    X_train, y, X_test, feat_names, X_train_df, X_test_df = build_features(
        train_clean, test_clean
    )
    # 导出模型输入表：训练集带 Survived 标签，测试集仅特征
    train_model_ready = X_train_df.copy()
    train_model_ready.insert(0, "Survived", train_clean["Survived"].astype(int).values)
    train_model_ready.to_csv(MODEL_TRAIN_PATH, index=False)
    X_test_df.to_csv(MODEL_TEST_PATH, index=False)
    print(f"[保存] 模型输入训练集 -> {MODEL_TRAIN_PATH}")
    print(f"[保存] 模型输入测试集 -> {MODEL_TEST_PATH}")
    print(f"特征维数: {X_train.shape[1]}")
    print(f"特征名: {feat_names}")
    print("模型输入训练集样例：")
    print(train_model_ready.head(5).to_string(index=False))

    print("\n" + "=" * 60)
    print("4. 三种梯度下降训练逻辑回归")
    print("=" * 60)

    # 超参数：SGD 学习率更小更稳；BGD 可用较大学习率
    configs = {
        "BGD": ("bgd", dict(lr=0.3, n_epochs=400, batch_size=32, l2=1e-3, seed=42)),
        "SGD": ("sgd", dict(lr=0.01, n_epochs=400, batch_size=1, l2=1e-3, seed=42)),
        "Mini-batch GD": ("mini_batch", dict(lr=0.08, n_epochs=400, batch_size=32, l2=1e-3, seed=42)),
    }

    histories = {}
    models = {}

    for name, (method, params) in configs.items():
        print(f"\n--- 训练 {name} ({method}) ---")
        model = LogisticRegressionGD(**params)
        model.fit(X_train, y, method=method)
        pred_tr = model.predict(X_train)
        acc = accuracy(y, pred_tr)
        print(f"最终 Loss={model.loss_history[-1]:.6f}, 训练集 Accuracy={acc:.4f}")
        histories[name] = model.loss_history
        models[name] = model

    # 保存 loss 历史
    loss_df = pd.DataFrame(histories)
    loss_df.index.name = "epoch"
    loss_df.to_csv(LOSS_CSV_PATH)
    print(f"\n[保存] 损失历史 -> {LOSS_CSV_PATH}")

    plot_loss_curves(histories, LOSS_CURVE_PATH)

    print("\n" + "=" * 60)
    print("5. 选择训练表现最好的模型，对测试集预测并写出 submit_v1.txt")
    print("=" * 60)
    # 简单策略：选训练集准确率最高的；若并列选最终 loss 最低
    best_name, best_model, best_acc = None, None, -1
    for name, model in models.items():
        acc = accuracy(y, model.predict(X_train))
        if acc > best_acc or (acc == best_acc and model.loss_history[-1] < best_model.loss_history[-1]):
            best_name, best_model, best_acc = name, model, acc

    print(f"选用模型: {best_name}, 训练集 Accuracy={best_acc:.4f}")
    test_pred = best_model.predict(X_test)
    assert len(test_pred) == 446, f"预测条数应为 446，实际 {len(test_pred)}"

    with open(SUBMIT_PATH, "w", encoding="utf-8") as f:
        for v in test_pred:
            f.write(f"{int(v)}\n")
    print(f"[保存] 预测结果 -> {SUBMIT_PATH}")
    print(f"预测分布: 存活={int(test_pred.sum())}, 遇难={int(len(test_pred) - test_pred.sum())}")

    # 额外：三种方法各自的预测分布（便于写报告）
    print("\n各方法测试集预测存活人数：")
    for name, model in models.items():
        p = model.predict(X_test)
        print(f"  {name}: Survived=1 共 {int(p.sum())} / {len(p)}")

    print("\n完成。")


if __name__ == "__main__":
    main()
