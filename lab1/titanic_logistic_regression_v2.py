# -*- coding: utf-8 -*-
"""
泰坦尼克逻辑回归 —— 第二轮（提准确率版本）
-----------------------------------------
在仍使用 BGD / SGD / Mini-batch GD 的前提下改进特征与训练策略。
第一次结果已备份在 results_v1_first/ 与 submit_v1.txt，本脚本不覆盖它们。
差异说明见：第一次与第二次对比说明.md
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import titanic_logistic_regression as v1

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "results_v2_improved"
OUT_DIR.mkdir(exist_ok=True)

SUBMIT_V2 = BASE_DIR / "submit_v2.txt"
LOSS_PNG = OUT_DIR / "loss_curves.png"
LOSS_CSV = OUT_DIR / "loss_history.csv"
MODEL_TRAIN = OUT_DIR / "titanic_model_ready_train.csv"
MODEL_TEST = OUT_DIR / "titanic_model_ready_test.csv"

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def build_features_v2(train_clean: pd.DataFrame, test_clean: pd.DataFrame):
    """
    第二轮特征（相对第一轮的主要改动）：
    1) 去掉原始 Fare，只保留 FareLog（减少冗余与极端值）
    2) 增加 IsChild / IsElder / SmallFamily / LargeFamily
    3) 增加交互项：Sex×Pclass、Sex×Age、Sex×FareLog、Pclass×Age、Child×Sex
    4) Deck One-Hot 精简为 B/C/D/E/Unknown（去掉稀有甲板噪声）
    5) 连续特征与交互项做 Z-score
    """

    def fe(df: pd.DataFrame) -> pd.DataFrame:
        x = pd.DataFrame(index=df.index)
        sex = (df["Sex"] == "male").astype(float)
        pclass = df["Pclass"].astype(float)
        age = df["Age"].astype(float)
        sib = df["SibSp"].astype(float)
        par = df["Parch"].astype(float)
        fare_log = np.log1p(df["Fare"].astype(float))
        fam = sib + par + 1.0

        x["Pclass"] = pclass
        x["Sex"] = sex
        x["Age"] = age
        x["SibSp"] = sib
        x["Parch"] = par
        x["FareLog"] = fare_log
        x["FamilySize"] = fam
        x["IsAlone"] = (fam == 1).astype(float)
        x["IsChild"] = (age < 16).astype(float)
        x["IsElder"] = (age >= 60).astype(float)
        x["SmallFamily"] = ((fam >= 2) & (fam <= 4)).astype(float)
        x["LargeFamily"] = (fam >= 5).astype(float)
        x["HasCabin"] = df["Cabin"].notna().astype(float)

        # 交互特征（Titanic 中“女性+舱位/年龄”等非线性关系）
        x["Sex_Pclass"] = sex * pclass
        x["Sex_Age"] = sex * age
        x["Sex_FareLog"] = sex * fare_log
        x["Pclass_Age"] = pclass * age
        x["Child_Sex"] = x["IsChild"] * sex

        deck = v1.extract_cabin_deck(df["Cabin"])
        for d in ["B", "C", "D", "E", "Unknown"]:
            x[f"Deck_{d}"] = (deck == d).astype(float)
        for e in ["C", "Q", "S"]:
            x[f"Emb_{e}"] = (df["Embarked"] == e).astype(float)
        return x

    X_train = fe(train_clean)
    X_test = fe(test_clean)

    cont_cols = [
        "Age", "FareLog", "SibSp", "Parch", "FamilySize", "Pclass",
        "Sex_Pclass", "Sex_Age", "Sex_FareLog", "Pclass_Age",
    ]
    means = X_train[cont_cols].mean()
    stds = X_train[cont_cols].std().replace(0, 1.0)
    X_train[cont_cols] = (X_train[cont_cols] - means) / stds
    X_test[cont_cols] = (X_test[cont_cols] - means) / stds

    y = train_clean["Survived"].astype(float).values
    return X_train.values.astype(float), y, X_test.values.astype(float), list(X_train.columns), X_train, X_test


def tune_threshold(y_true, prob, grid=None):
    """在验证集上搜索最优分类阈值。"""
    if grid is None:
        grid = np.linspace(0.30, 0.70, 41)
    best_t, best_acc = 0.5, -1.0
    for t in grid:
        acc = float(np.mean(y_true == (prob >= t)))
        if acc > best_acc:
            best_acc, best_t = acc, float(t)
    return best_t, best_acc


def main():
    print("=" * 60)
    print("第二轮：改进特征 + 阈值调参（保留第一轮结果不动）")
    print("=" * 60)

    train_raw = pd.read_csv(v1.TRAIN_PATH)
    test_raw = pd.read_csv(v1.TEST_PATH)
    train_clean, test_clean = v1.clean_with_train_stats(train_raw, test_raw)

    X, y, X_test, feat_names, X_df, X_test_df = build_features_v2(train_clean, test_clean)
    print(f"特征维数: {len(feat_names)}")
    print(f"特征: {feat_names}")

    # 导出第二轮模型输入表
    train_ready = X_df.copy()
    train_ready.insert(0, "Survived", train_clean["Survived"].astype(int).values)
    train_ready.to_csv(MODEL_TRAIN, index=False)
    X_test_df.to_csv(MODEL_TEST, index=False)
    print(f"[保存] {MODEL_TRAIN}")
    print(f"[保存] {MODEL_TEST}")

    # 8:2 划分，用于选模型与阈值（最终仍用全训练集重训）
    rng = np.random.default_rng(42)
    idx = rng.permutation(len(y))
    cut = int(0.8 * len(y))
    tr_i, va_i = idx[:cut], idx[cut:]

    # 相对第一轮：更长训练、略减弱 L2、Mini-batch 更小
    configs = {
        "BGD": ("bgd", dict(lr=0.2, n_epochs=800, batch_size=32, l2=5e-4, seed=42)),
        "SGD": ("sgd", dict(lr=0.005, n_epochs=600, batch_size=1, l2=5e-4, seed=42)),
        "Mini-batch GD": ("mini_batch", dict(lr=0.08, n_epochs=800, batch_size=24, l2=2e-4, seed=42)),
    }

    histories = {}
    val_records = {}

    for name, (method, params) in configs.items():
        print(f"\n--- 验证阶段训练 {name} ---")
        model = v1.LogisticRegressionGD(**params)
        model.fit(X[tr_i], y[tr_i], method=method)
        thr, val_acc = tune_threshold(y[va_i], model.predict_proba(X[va_i]))
        tr_acc = v1.accuracy(y[tr_i], (model.predict_proba(X[tr_i]) >= thr).astype(int))
        print(f"  验证集 Acc={val_acc:.4f}, 训练片段 Acc={tr_acc:.4f}, 最优阈值={thr:.2f}, Loss={model.loss_history[-1]:.4f}")
        val_records[name] = {"method": method, "params": params, "threshold": thr, "val_acc": val_acc}

    # 选验证准确率最高者；并列取阈值更接近 0.5 者（更稳）
    best_name = max(
        val_records.keys(),
        key=lambda n: (val_records[n]["val_acc"], -abs(val_records[n]["threshold"] - 0.5)),
    )
    best = val_records[best_name]
    print(f"\n验证阶段优胜: {best_name}, val_acc={best['val_acc']:.4f}, thr={best['threshold']:.2f}")

    # 全训练集重训三种方法（画 loss + 最终预测）
    print("\n--- 全训练集重训 ---")
    final_models = {}
    for name, (method, params) in configs.items():
        model = v1.LogisticRegressionGD(**params)
        model.fit(X, y, method=method)
        thr = val_records[name]["threshold"]
        acc = v1.accuracy(y, (model.predict_proba(X) >= thr).astype(int))
        print(f"{name}: 全训练 Acc@{thr:.2f}={acc:.4f}, Loss={model.loss_history[-1]:.6f}")
        histories[name] = model.loss_history
        final_models[name] = (model, thr, acc)

    # 各方法 epoch 数可能不同，按列分别写出
    max_len = max(len(h) for h in histories.values())
    loss_df = pd.DataFrame({
        name: h + [np.nan] * (max_len - len(h)) for name, h in histories.items()
    })
    loss_df.index.name = "epoch"
    loss_df.to_csv(LOSS_CSV)
    v1.plot_loss_curves(histories, LOSS_PNG)

    # 用验证优胜方法 + 其阈值预测测试集
    best_model, best_thr, best_acc = final_models[best_name]
    test_pred = (best_model.predict_proba(X_test) >= best_thr).astype(int)
    assert len(test_pred) == 446

    with open(SUBMIT_V2, "w", encoding="utf-8") as f:
        for v in test_pred:
            f.write(f"{int(v)}\n")
    # 同步一份到 results_v2
    with open(OUT_DIR / "submit.txt", "w", encoding="utf-8") as f:
        for v in test_pred:
            f.write(f"{int(v)}\n")

    # 与第一轮提交对比差异条数
    v1_pred = np.array([int(x.strip()) for x in open(BASE_DIR / "submit_v1.txt", encoding="utf-8")])
    diff_n = int(np.sum(v1_pred != test_pred))
    print(f"\n[保存] 第二轮预测 -> {SUBMIT_V2}")
    print(f"选用: {best_name}, 全训练 Acc={best_acc:.4f}, 阈值={best_thr:.2f}")
    print(f"预测分布: 存活={int(test_pred.sum())}, 遇难={int(len(test_pred)-test_pred.sum())}")
    print(f"与第一轮 submit_v1.txt 不同的行数: {diff_n} / 446")

    # 简要指标表
    summary = []
    for name, (model, thr, acc) in final_models.items():
        summary.append({
            "method": name,
            "threshold": thr,
            "train_acc": acc,
            "val_acc": val_records[name]["val_acc"],
            "final_loss": model.loss_history[-1],
            "test_survived_pred": int((model.predict_proba(X_test) >= thr).sum()),
        })
    pd.DataFrame(summary).to_csv(OUT_DIR / "metrics_summary.csv", index=False)
    print(f"[保存] {OUT_DIR / 'metrics_summary.csv'}")
    print("完成。")


if __name__ == "__main__":
    main()
