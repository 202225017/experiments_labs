# -*- coding: utf-8 -*-
"""
泰坦尼克逻辑回归 —— 第三轮（剔除低贡献项 + 新构造特征）
----------------------------------------------------
仍使用 BGD / SGD / Mini-batch GD。
不覆盖 submit_v1.txt、submit_v2.txt 及 results_v1_first/、results_v2_improved/。
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import titanic_logistic_regression as v1

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "results_v3_pruned"
OUT_DIR.mkdir(exist_ok=True)

SUBMIT_V3 = BASE_DIR / "submit_v3.txt"
LOSS_PNG = OUT_DIR / "loss_curves.png"
LOSS_CSV = OUT_DIR / "loss_history.csv"
MODEL_TRAIN = OUT_DIR / "titanic_model_ready_train.csv"
MODEL_TEST = OUT_DIR / "titanic_model_ready_test.csv"
FEAT_NOTE = OUT_DIR / "feature_changes.txt"

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def build_features_v3(train_clean: pd.DataFrame, test_clean: pd.DataFrame):
    """
    第三轮特征设计：

    【相对第二轮剔除 / 弱化】
    - 去掉：SibSp、Parch、FamilySize、Age（原始连续）、IsElder、
            Sex_FareLog、Pclass_Age、Deck_B/C/D/Unknown、Emb_Q
      原因：|系数|较小或与其它特征高度冗余（已由家庭指示/交互项覆盖）

    【保留的高贡献结构】
    - Sex、IsChild、Child_Sex、LargeFamily、SmallFamily、Sex_Age、
      Sex_Pclass、HasCabin、Deck_E、Emb_S 等

    【新构造】
    - Pclass One-Hot（Pclass_1/2，以 3 等舱为基准）
    - FarePerPersonLog = log1p(Fare / FamilySize)：人均票价
    - Female_Pclass1 / Female_Pclass3 / Male_Pclass3：关键生存组合
    - Mother：成年女性且有子女
    - Alone_Male：独自男性（高危）
    """

    def fe(df: pd.DataFrame) -> pd.DataFrame:
        x = pd.DataFrame(index=df.index)
        sex = (df["Sex"] == "male").astype(float)
        female = 1.0 - sex
        pclass = df["Pclass"].astype(float)
        age = df["Age"].astype(float)
        sib = df["SibSp"].astype(float)
        par = df["Parch"].astype(float)
        fare = df["Fare"].astype(float)
        fam = sib + par + 1.0
        fare_log = np.log1p(fare)
        fare_pp = np.log1p(fare / fam)

        # ---- 核心主效应 ----
        x["Sex"] = sex
        x["Pclass_1"] = (pclass == 1).astype(float)
        x["Pclass_2"] = (pclass == 2).astype(float)
        x["FareLog"] = fare_log
        x["FarePerPersonLog"] = fare_pp  # 新：人均票价对数

        # ---- 人群 / 家庭（替代原始 SibSp/Parch/FamilySize/Age）----
        x["IsChild"] = (age < 16).astype(float)
        x["IsAlone"] = (fam == 1).astype(float)
        x["LargeFamily"] = (fam >= 5).astype(float)
        x["SmallFamily"] = ((fam >= 2) & (fam <= 4)).astype(float)

        # ---- 舱位 / 港口（精简）----
        x["HasCabin"] = df["Cabin"].notna().astype(float)
        deck = v1.extract_cabin_deck(df["Cabin"])
        x["Deck_E"] = (deck == "E").astype(float)  # 第二轮中贡献突出，单独保留
        x["Emb_S"] = (df["Embarked"] == "S").astype(float)
        x["Emb_C"] = (df["Embarked"] == "C").astype(float)

        # ---- 保留的高贡献交互 ----
        x["Sex_Pclass"] = sex * pclass
        x["Sex_Age"] = sex * age
        x["Child_Sex"] = x["IsChild"] * sex

        # ---- 新构造的组合指示 ----
        x["Female_Pclass1"] = female * (pclass == 1).astype(float)
        x["Female_Pclass3"] = female * (pclass == 3).astype(float)
        x["Male_Pclass3"] = sex * (pclass == 3).astype(float)
        x["Mother"] = (female * (par > 0) * (age > 18)).astype(float)
        x["Alone_Male"] = x["IsAlone"] * sex
        return x

    X_train = fe(train_clean)
    X_test = fe(test_clean)

    # 仅对连续/近似连续列做 Z-score
    cont_cols = ["FareLog", "FarePerPersonLog", "Sex_Pclass", "Sex_Age"]
    means = X_train[cont_cols].mean()
    stds = X_train[cont_cols].std().replace(0, 1.0)
    X_train[cont_cols] = (X_train[cont_cols] - means) / stds
    X_test[cont_cols] = (X_test[cont_cols] - means) / stds

    y = train_clean["Survived"].astype(float).values
    return (
        X_train.values.astype(float),
        y,
        X_test.values.astype(float),
        list(X_train.columns),
        X_train,
        X_test,
    )


def tune_threshold(y_true, prob, grid=None):
    if grid is None:
        grid = np.linspace(0.25, 0.75, 51)
    best_t, best_acc = 0.5, -1.0
    for t in grid:
        acc = float(np.mean(y_true == (prob >= t)))
        if acc > best_acc:
            best_acc, best_t = acc, float(t)
    return best_t, best_acc


def main():
    print("=" * 60)
    print("第三轮：剔除低贡献项 + 新特征（保留 v1/v2）")
    print("=" * 60)

    # 安全检查：不覆盖前两次
    for p in [BASE_DIR / "submit_v1.txt", BASE_DIR / "submit_v2.txt"]:
        if not p.exists():
            raise FileNotFoundError(f"缺少前次结果文件: {p}")

    train_raw = pd.read_csv(v1.TRAIN_PATH)
    test_raw = pd.read_csv(v1.TEST_PATH)
    train_clean, test_clean = v1.clean_with_train_stats(train_raw, test_raw)

    X, y, X_test, feat_names, X_df, X_test_df = build_features_v3(train_clean, test_clean)
    print(f"特征维数: {len(feat_names)}")
    print(f"特征: {feat_names}")

    note = """第三轮相对第二轮的特征变更
==============================
剔除（低贡献/冗余）:
  SibSp, Parch, FamilySize, Age, IsElder, Sex_FareLog, Pclass_Age,
  Deck_B, Deck_C, Deck_D, Deck_Unknown, Emb_Q, 原始线性 Pclass

保留（高贡献）:
  Sex, IsChild, Child_Sex, LargeFamily, SmallFamily, IsAlone,
  Sex_Age, Sex_Pclass, HasCabin, Deck_E, Emb_S, FareLog 等

新构造:
  Pclass_1, Pclass_2（舱位 One-Hot）
  FarePerPersonLog（人均票价对数）
  Female_Pclass1, Female_Pclass3, Male_Pclass3
  Mother, Alone_Male, Emb_C
"""
    FEAT_NOTE.write_text(note, encoding="utf-8")

    train_ready = X_df.copy()
    train_ready.insert(0, "Survived", train_clean["Survived"].astype(int).values)
    train_ready.to_csv(MODEL_TRAIN, index=False)
    X_test_df.to_csv(MODEL_TEST, index=False)
    print(f"[保存] {MODEL_TRAIN}")
    print(f"[保存] {MODEL_TEST}")

    rng = np.random.default_rng(42)
    idx = rng.permutation(len(y))
    cut = int(0.8 * len(y))
    tr_i, va_i = idx[:cut], idx[cut:]

    # 三种 GD；Mini-batch 用验证中较优的一组超参
    configs = {
        "BGD": ("bgd", dict(lr=0.15, n_epochs=1000, batch_size=32, l2=1e-4, seed=42)),
        "SGD": ("sgd", dict(lr=0.004, n_epochs=700, batch_size=1, l2=1e-4, seed=42)),
        "Mini-batch GD": ("mini_batch", dict(lr=0.1, n_epochs=1000, batch_size=16, l2=1e-4, seed=42)),
    }

    val_records = {}
    for name, (method, params) in configs.items():
        print(f"\n--- 验证阶段 {name} ---")
        model = v1.LogisticRegressionGD(**params)
        model.fit(X[tr_i], y[tr_i], method=method)
        thr, val_acc = tune_threshold(y[va_i], model.predict_proba(X[va_i]))
        tr_acc = v1.accuracy(y[tr_i], (model.predict_proba(X[tr_i]) >= thr).astype(int))
        print(f"  val Acc={val_acc:.4f}, train-split Acc={tr_acc:.4f}, thr={thr:.2f}, loss={model.loss_history[-1]:.4f}")
        val_records[name] = {"method": method, "params": params, "threshold": thr, "val_acc": val_acc}

    best_name = max(
        val_records.keys(),
        key=lambda n: (val_records[n]["val_acc"], -abs(val_records[n]["threshold"] - 0.5)),
    )
    print(f"\n验证优胜: {best_name}, val={val_records[best_name]['val_acc']:.4f}, thr={val_records[best_name]['threshold']:.2f}")

    print("\n--- 全训练集重训 ---")
    histories = {}
    final_models = {}
    for name, (method, params) in configs.items():
        model = v1.LogisticRegressionGD(**params)
        model.fit(X, y, method=method)
        thr = val_records[name]["threshold"]
        acc = v1.accuracy(y, (model.predict_proba(X) >= thr).astype(int))
        print(f"{name}: Acc@{thr:.2f}={acc:.4f}, Loss={model.loss_history[-1]:.6f}")
        histories[name] = model.loss_history
        final_models[name] = (model, thr, acc)

    max_len = max(len(h) for h in histories.values())
    loss_df = pd.DataFrame({n: h + [np.nan] * (max_len - len(h)) for n, h in histories.items()})
    loss_df.index.name = "epoch"
    loss_df.to_csv(LOSS_CSV)
    v1.plot_loss_curves(histories, LOSS_PNG)

    best_model, best_thr, best_acc = final_models[best_name]
    test_pred = (best_model.predict_proba(X_test) >= best_thr).astype(int)
    assert len(test_pred) == 446

    for path in [SUBMIT_V3, OUT_DIR / "submit.txt"]:
        with open(path, "w", encoding="utf-8") as f:
            for v in test_pred:
                f.write(f"{int(v)}\n")

    v1_pred = np.array([int(x.strip()) for x in open(BASE_DIR / "submit_v1.txt", encoding="utf-8")])
    v2_pred = np.array([int(x.strip()) for x in open(BASE_DIR / "submit_v2.txt", encoding="utf-8")])
    print(f"\n[保存] {SUBMIT_V3}")
    print(f"选用: {best_name}, 全训练 Acc={best_acc:.4f}, 阈值={best_thr:.2f}")
    print(f"预测分布: 存活={int(test_pred.sum())}, 遇难={int(len(test_pred) - test_pred.sum())}")
    print(f"与 v1 不同行数: {int(np.sum(v1_pred != test_pred))} / 446")
    print(f"与 v2 不同行数: {int(np.sum(v2_pred != test_pred))} / 446")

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
    print("完成（v1/v2 文件未改动）。")


if __name__ == "__main__":
    main()
