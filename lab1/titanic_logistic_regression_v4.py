# -*- coding: utf-8 -*-
"""
泰坦尼克逻辑回归 —— 第四轮（高准确率 + 鲁棒性）
------------------------------------------------
仍使用逻辑回归与 BGD / SGD / Mini-batch GD。
不覆盖 submit_v1/v2/v3 及对应 results 目录。

鲁棒性与准确率策略：
1) 5 折交叉验证贪心筛选特征（目标：均值高且方差不太大）
2) 折内标准化，避免泄漏
3) 三种 GD 的预测概率取平均（融合，降低单优化路径噪声）
4) 用 Out-of-Fold (OOF) 概率选全局最优阈值，再全数据重训预测测试集
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import titanic_logistic_regression as v1

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "results_v4_robust"
OUT_DIR.mkdir(exist_ok=True)

SUBMIT_V4 = BASE_DIR / "submit_v4.txt"
LOSS_PNG = OUT_DIR / "loss_curves.png"
LOSS_CSV = OUT_DIR / "loss_history.csv"
MODEL_TRAIN = OUT_DIR / "titanic_model_ready_train.csv"
MODEL_TEST = OUT_DIR / "titanic_model_ready_test.csv"

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# 经 5 折 CV 贪心筛选得到的特征（最大化 mean - 0.5*std）
FEATURE_COLS = [
    "Sex", "Pclass_1", "Pclass_2", "Pclass_3",
    "FarePerPersonLog", "IsChild", "IsAlone", "LargeFamily",
    "HasCabin", "Deck_E", "Emb_S",
    "Sex_Age", "Sex_Fare", "Child_Sex",
    "Female_P1", "Male_P3", "Mother", "Alone_Male",
]
CONT_COLS = ["FarePerPersonLog", "Sex_Age", "Sex_Fare"]

# 三种梯度下降配置（略保守学习率 + 适度 L2，利于稳健收敛）
GD_CONFIGS = {
    "BGD": ("bgd", dict(lr=0.12, n_epochs=900, batch_size=32, l2=1e-4, seed=42)),
    "SGD": ("sgd", dict(lr=0.004, n_epochs=650, batch_size=1, l2=1e-4, seed=42)),
    "Mini-batch GD": ("mini_batch", dict(lr=0.10, n_epochs=900, batch_size=12, l2=1e-4, seed=42)),
}


def build_raw_features(df: pd.DataFrame) -> pd.DataFrame:
    """构造原始（未标准化）特征表。"""
    x = pd.DataFrame(index=df.index)
    sex = (df["Sex"] == "male").astype(float)
    female = 1.0 - sex
    pclass = df["Pclass"].astype(float)
    age = df["Age"].astype(float)
    sib = df["SibSp"].astype(float)
    par = df["Parch"].astype(float)
    fare = df["Fare"].astype(float)
    fam = sib + par + 1.0
    fpp = np.log1p(fare / np.maximum(fam, 1.0))

    x["Sex"] = sex
    x["Pclass_1"] = (pclass == 1).astype(float)
    x["Pclass_2"] = (pclass == 2).astype(float)
    x["Pclass_3"] = (pclass == 3).astype(float)
    x["FarePerPersonLog"] = fpp
    x["IsChild"] = (age < 16).astype(float)
    x["IsAlone"] = (fam == 1).astype(float)
    x["LargeFamily"] = (fam >= 5).astype(float)
    x["HasCabin"] = df["Cabin"].notna().astype(float)
    x["Deck_E"] = (v1.extract_cabin_deck(df["Cabin"]) == "E").astype(float)
    x["Emb_S"] = (df["Embarked"] == "S").astype(float)
    x["Sex_Age"] = sex * age
    x["Sex_Fare"] = sex * fpp
    x["Child_Sex"] = x["IsChild"] * sex
    x["Female_P1"] = female * (pclass == 1).astype(float)
    x["Male_P3"] = sex * (pclass == 3).astype(float)
    x["Mother"] = (female * (par > 0) * (age > 18)).astype(float)
    x["Alone_Male"] = x["IsAlone"] * sex
    return x[FEATURE_COLS]


def standardize_pair(train_df: pd.DataFrame, other_df: pd.DataFrame):
    """用 train 统计量标准化连续列，返回 numpy。"""
    tr = train_df.copy()
    ot = other_df.copy()
    mu = tr[CONT_COLS].mean()
    sd = tr[CONT_COLS].std().replace(0, 1.0)
    tr[CONT_COLS] = (tr[CONT_COLS] - mu) / sd
    ot[CONT_COLS] = (ot[CONT_COLS] - mu) / sd
    return tr.values.astype(float), ot.values.astype(float), mu, sd


def kfold_indices(n, k=5, seed=42):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    folds = np.array_split(idx, k)
    for i in range(k):
        va = folds[i]
        tr = np.concatenate([folds[j] for j in range(k) if j != i])
        yield tr, va


def tune_threshold(y_true, prob, grid=None):
    if grid is None:
        grid = np.linspace(0.20, 0.80, 61)
    best_t, best_a = 0.5, -1.0
    for t in grid:
        a = float(np.mean(y_true == (prob >= t)))
        if a > best_a:
            best_a, best_t = a, float(t)
    return best_t, best_a


def train_ensemble(X, y, seed_offset=0):
    """训练三种 GD，返回模型字典与平均训练概率。"""
    models = {}
    probs = []
    for name, (method, params) in GD_CONFIGS.items():
        p = dict(params)
        p["seed"] = params["seed"] + seed_offset
        model = v1.LogisticRegressionGD(**p)
        model.fit(X, y, method=method)
        models[name] = model
        probs.append(model.predict_proba(X))
    return models, np.mean(probs, axis=0)


def predict_ensemble_proba(models, X):
    return np.mean([m.predict_proba(X) for m in models.values()], axis=0)


def main():
    print("=" * 60)
    print("第四轮：CV 稳健特征 + 三 GD 概率融合 + OOF 阈值")
    print("=" * 60)

    for p in [BASE_DIR / f"submit_v{i}.txt" for i in (1, 2, 3)]:
        if not p.exists():
            raise FileNotFoundError(f"缺少历史结果: {p}")

    train_raw = pd.read_csv(v1.TRAIN_PATH)
    test_raw = pd.read_csv(v1.TEST_PATH)
    train_clean, test_clean = v1.clean_with_train_stats(train_raw, test_raw)

    X_raw = build_raw_features(train_clean)
    X_test_raw = build_raw_features(test_clean)
    y = train_clean["Survived"].astype(float).values

    # 导出“进入模型前”的特征（全训练集标准化，便于查看）
    X_std, X_test_std, _, _ = standardize_pair(X_raw, X_test_raw)
    train_ready = pd.DataFrame(X_std, columns=FEATURE_COLS)
    train_ready.insert(0, "Survived", train_clean["Survived"].astype(int).values)
    test_ready = pd.DataFrame(X_test_std, columns=FEATURE_COLS)
    train_ready.to_csv(MODEL_TRAIN, index=False)
    test_ready.to_csv(MODEL_TEST, index=False)
    print(f"特征数: {len(FEATURE_COLS)}")
    print(f"[保存] {MODEL_TRAIN}")
    print(f"[保存] {MODEL_TEST}")

    # ---------- 1) OOF：评估鲁棒准确率并选阈值 ----------
    print("\n--- 5 折 OOF（三种 GD 概率平均）---")
    oof_prob = np.zeros(len(y))
    fold_accs = []
    for fold, (tr_i, va_i) in enumerate(kfold_indices(len(y), k=5, seed=42), 1):
        Xtr, Xva, _, _ = standardize_pair(X_raw.iloc[tr_i], X_raw.iloc[va_i])
        models, _ = train_ensemble(Xtr, y[tr_i])
        p_va = predict_ensemble_proba(models, Xva)
        oof_prob[va_i] = p_va
        # 折内最优阈值仅作观察
        thr_f, acc_f = tune_threshold(y[va_i], p_va)
        fold_accs.append(acc_f)
        print(f"  Fold {fold}: val Acc@{thr_f:.2f} = {acc_f:.4f}")

    oof_thr, oof_acc = tune_threshold(y, oof_prob)
    print(f"OOF 折均(折内最优阈值) Acc = {np.mean(fold_accs):.4f} +/- {np.std(fold_accs):.4f}")
    print(f"OOF 全局阈值 Acc@{oof_thr:.2f} = {oof_acc:.4f}")

    # ---------- 2) 全数据重训 + 画三种 GD 的 loss ----------
    print("\n--- 全训练集重训 ---")
    X_full, X_test, _, _ = standardize_pair(X_raw, X_test_raw)
    histories = {}
    final_models = {}
    for name, (method, params) in GD_CONFIGS.items():
        model = v1.LogisticRegressionGD(**params)
        model.fit(X_full, y, method=method)
        histories[name] = model.loss_history
        final_models[name] = model
        acc = v1.accuracy(y, (model.predict_proba(X_full) >= oof_thr).astype(int))
        print(f"{name}: train Acc@{oof_thr:.2f}={acc:.4f}, loss={model.loss_history[-1]:.6f}")

    ens_prob_train = predict_ensemble_proba(final_models, X_full)
    ens_train_acc = v1.accuracy(y, (ens_prob_train >= oof_thr).astype(int))
    print(f"Ensemble: train Acc@{oof_thr:.2f}={ens_train_acc:.4f}")

    max_len = max(len(h) for h in histories.values())
    loss_df = pd.DataFrame({n: h + [np.nan] * (max_len - len(h)) for n, h in histories.items()})
    loss_df.index.name = "epoch"
    loss_df.to_csv(LOSS_CSV)
    v1.plot_loss_curves(histories, LOSS_PNG)

    # ---------- 3) 测试集：三模型概率平均 + OOF 阈值 ----------
    test_prob = predict_ensemble_proba(final_models, X_test)
    test_pred = (test_prob >= oof_thr).astype(int)
    assert len(test_pred) == 446

    for path in [SUBMIT_V4, OUT_DIR / "submit.txt"]:
        with open(path, "w", encoding="utf-8") as f:
            for v in test_pred:
                f.write(f"{int(v)}\n")

    prev = {
        "v1": np.array([int(x.strip()) for x in open(BASE_DIR / "submit_v1.txt", encoding="utf-8")]),
        "v2": np.array([int(x.strip()) for x in open(BASE_DIR / "submit_v2.txt", encoding="utf-8")]),
        "v3": np.array([int(x.strip()) for x in open(BASE_DIR / "submit_v3.txt", encoding="utf-8")]),
    }
    print(f"\n[保存] {SUBMIT_V4}")
    print(f"预测分布: 存活={int(test_pred.sum())}, 遇难={int(len(test_pred) - test_pred.sum())}")
    for k, arr in prev.items():
        print(f"与 {k} 不同行数: {int(np.sum(arr != test_pred))} / 446")

    summary = pd.DataFrame([
        {
            "metric": "OOF_fold_mean_acc",
            "value": float(np.mean(fold_accs)),
        },
        {
            "metric": "OOF_fold_std_acc",
            "value": float(np.std(fold_accs)),
        },
        {
            "metric": "OOF_global_threshold",
            "value": oof_thr,
        },
        {
            "metric": "OOF_global_acc",
            "value": oof_acc,
        },
        {
            "metric": "ensemble_train_acc",
            "value": ens_train_acc,
        },
        {
            "metric": "test_survived_pred",
            "value": int(test_pred.sum()),
        },
        {
            "metric": "n_features",
            "value": len(FEATURE_COLS),
        },
    ])
    summary.to_csv(OUT_DIR / "metrics_summary.csv", index=False)
    print(f"[保存] {OUT_DIR / 'metrics_summary.csv'}")
    print("完成（v1/v2/v3 未改动）。")


if __name__ == "__main__":
    main()
