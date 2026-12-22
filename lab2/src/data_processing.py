"""Auditable Titanic data cleaning and leakage-free preprocessing.

All learned parameters are fitted on the training frame only. The test feature
frame is transformed with those frozen parameters. Ground-truth test labels are
not accepted by this module.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, StandardScaler


FEATURE_COLUMNS = [
    "Pclass",
    "Sex",
    "Age",
    "SibSp",
    "Parch",
    "Fare",
    "Cabin",
    "Embarked",
]

PCLASS_CATEGORIES = ["1", "2", "3"]
SEX_CATEGORIES = ["female", "male"]
EMBARKED_CATEGORIES = ["C", "Q", "S"]
CABIN_DECK_CATEGORIES = ["A", "B", "C", "D", "E", "F", "G", "T", "Unknown"]

AGE_MIN = 0.0
AGE_MAX = 100.0
FAMILY_MIN = 0
FAMILY_MAX = 10
FARE_MIN = 0.0
FARE_MAX = 1000.0


def _text(series: pd.Series) -> pd.Series:
    """Strip and lowercase string-like values while retaining missing values."""
    return series.astype("string").str.strip().str.lower()


def normalize_pclass(series: pd.Series) -> pd.Series:
    values = _text(series)
    aliases = {
        "1": "1",
        "1.0": "1",
        "first": "1",
        "2": "2",
        "2.0": "2",
        "second": "2",
        "3": "3",
        "3.0": "3",
        "third": "3",
    }
    mapped = values.map(aliases)
    return mapped.where(mapped.isin(PCLASS_CATEGORIES))


def normalize_sex(series: pd.Series) -> pd.Series:
    values = _text(series)
    aliases = {
        "male": "male",
        "man": "male",
        "m": "male",
        "female": "female",
        "woman": "female",
        "f": "female",
    }
    mapped = values.map(aliases)
    return mapped.where(mapped.isin(SEX_CATEGORIES))


def normalize_embarked(series: pd.Series) -> pd.Series:
    values = _text(series)
    aliases = {
        "s": "S",
        "southampton": "S",
        "c": "C",
        "cherbourg": "C",
        "q": "Q",
        "queenstown": "Q",
    }
    mapped = values.map(aliases)
    return mapped.where(mapped.isin(EMBARKED_CATEGORIES))


def extract_cabin_deck(series: pd.Series) -> pd.Series:
    values = series.astype("string").str.strip().str.upper()
    missing_or_placeholder = values.isna() | values.isin({"", "UNKNOWN", "NAN", "NONE"})
    first = values.str.slice(0, 1)
    valid = first.isin(CABIN_DECK_CATEGORIES[:-1])
    return first.where(valid & ~missing_or_placeholder, "Unknown").astype("string")


def _numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").astype(float)


def prepare_unimputed(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize aliases and mark invalid numeric/category values as missing."""
    missing = [column for column in FEATURE_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"Missing required feature columns: {missing}")

    out = pd.DataFrame(index=df.index)
    out["Pclass"] = normalize_pclass(df["Pclass"])
    out["Sex"] = normalize_sex(df["Sex"])
    out["Age"] = _numeric(df["Age"]).where(
        lambda s: s.between(AGE_MIN, AGE_MAX, inclusive="both")
    )
    out["SibSp"] = _numeric(df["SibSp"]).where(
        lambda s: s.between(FAMILY_MIN, FAMILY_MAX, inclusive="both")
    )
    out["Parch"] = _numeric(df["Parch"]).where(
        lambda s: s.between(FAMILY_MIN, FAMILY_MAX, inclusive="both")
    )
    out["Fare"] = _numeric(df["Fare"]).where(
        lambda s: s.between(FARE_MIN, FARE_MAX, inclusive="both")
    )
    out["CabinDeck"] = extract_cabin_deck(df["Cabin"])
    out["Embarked"] = normalize_embarked(df["Embarked"])
    return out


def _numeric_range(df: pd.DataFrame, column: str) -> dict[str, float | None]:
    values = pd.to_numeric(df[column], errors="coerce")
    finite = values[np.isfinite(values)]
    if finite.empty:
        return {"min": None, "max": None}
    return {"min": float(finite.min()), "max": float(finite.max())}


def invalid_count(df: pd.DataFrame, column: str) -> int:
    if column == "Pclass":
        return int(normalize_pclass(df[column]).isna().sum())
    if column == "Sex":
        return int(normalize_sex(df[column]).isna().sum())
    if column == "Embarked":
        return int(normalize_embarked(df[column]).isna().sum())
    if column == "Age":
        values = _numeric(df[column])
        return int((values.notna() & ~values.between(AGE_MIN, AGE_MAX)).sum())
    if column in {"SibSp", "Parch"}:
        values = _numeric(df[column])
        return int((values.notna() & ~values.between(FAMILY_MIN, FAMILY_MAX)).sum())
    if column == "Fare":
        values = _numeric(df[column])
        return int((values.notna() & ~values.between(FARE_MIN, FARE_MAX)).sum())
    if column == "Cabin":
        return 0
    if column == "Survived":
        values = pd.to_numeric(df[column], errors="coerce")
        return int((values.notna() & ~values.isin([0, 1])).sum())
    return 0


def build_data_audit(
    train_raw: pd.DataFrame, test_raw: pd.DataFrame
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for dataset, df, expected_columns in [
        ("train", train_raw, ["Survived", *FEATURE_COLUMNS]),
        ("test", test_raw, FEATURE_COLUMNS),
    ]:
        extra = [column for column in df.columns if column not in expected_columns]
        absent = [column for column in expected_columns if column not in df.columns]
        if extra or absent:
            raise AssertionError(
                f"{dataset} columns differ from specification; absent={absent}, extra={extra}"
            )

        for column in expected_columns:
            numeric_stats = (
                _numeric_range(df, column)
                if column
                in {"Survived", "Age", "SibSp", "Parch", "Fare"}
                else {"min": None, "max": None}
            )
            rows.append(
                {
                    "dataset": dataset,
                    "column": column,
                    "dtype": str(df[column].dtype),
                    "rows": len(df),
                    "raw_missing": int(df[column].isna().sum()),
                    "raw_missing_pct": round(
                        100.0 * df[column].isna().mean(), 4
                    ),
                    "valid_unique": int(df[column].nunique(dropna=True)),
                    "invalid_count": invalid_count(df, column),
                    "min": numeric_stats["min"],
                    "max": numeric_stats["max"],
                }
            )
    return pd.DataFrame(rows)


def build_raw_value_counts(df: pd.DataFrame, dataset: str) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    for column in ["Pclass", "Sex", "Embarked", "Cabin"]:
        counts = df[column].value_counts(dropna=False).sort_index()
        for value, count in counts.items():
            if pd.isna(value):
                shown = "<MISSING>"
            else:
                shown = str(value)
            records.append(
                {
                    "dataset": dataset,
                    "column": column,
                    "raw_value": shown,
                    "count": int(count),
                }
            )
    return pd.DataFrame(records)


def duplicate_audit(train_raw: pd.DataFrame, test_raw: pd.DataFrame) -> dict[str, Any]:
    feature_groups = (
        train_raw.groupby(FEATURE_COLUMNS, dropna=False)["Survived"]
        .agg(count="size", label_count="nunique", min_label="min", max_label="max")
        .reset_index()
    )
    conflicts = feature_groups[feature_groups["label_count"] > 1].copy()
    return {
        "train_duplicate_rows_after_first": int(train_raw.duplicated().sum()),
        "test_duplicate_rows_after_first": int(test_raw.duplicated().sum()),
        "train_duplicate_feature_rows_after_first": int(
            train_raw.duplicated(subset=FEATURE_COLUMNS, keep="first").sum()
        ),
        "conflicting_feature_groups": int(len(conflicts)),
        "conflicting_feature_rows": int(conflicts["count"].sum()),
        "duplicate_action": "Retained all rows in original order; no deduplication.",
        "conflict_groups": conflicts.to_dict(orient="records"),
    }


def _group_key(pclass: Any, sex: Any) -> str:
    return f"{pclass}|{sex}"


@dataclass
class TransformResult:
    X: np.ndarray
    cleaned: pd.DataFrame
    fill_counts: dict[str, int]
    missing_before_fill: dict[str, int]


class TitanicPreprocessor:
    """Fit all state on training data and apply it unchanged to both splits."""

    def fit(self, train_raw: pd.DataFrame) -> "TitanicPreprocessor":
        self.train_raw = train_raw.copy()
        prepared = prepare_unimputed(train_raw)

        self.category_modes = {
            column: str(prepared[column].mode(dropna=True).iloc[0])
            for column in ["Pclass", "Sex", "Embarked"]
        }
        category_filled = prepared.copy()
        for column, mode in self.category_modes.items():
            category_filled[column] = category_filled[column].fillna(mode)

        age_valid = category_filled.dropna(subset=["Age"])
        group_series = age_valid.groupby(["Pclass", "Sex"])["Age"].median()
        self.age_group_medians = {
            _group_key(pclass, sex): float(value)
            for (pclass, sex), value in group_series.items()
        }
        self.global_age_median = float(age_valid["Age"].median())

        self.numeric_medians = {
            column: float(category_filled[column].median())
            for column in ["SibSp", "Parch", "Fare"]
        }

        imputed = self._impute_from_prepared(category_filled, return_counts=False)
        engineered = self._engineer(imputed)

        self.scaler = StandardScaler()
        self.scaler.fit(engineered[["Age", "SibSp", "Parch", "logFare"]])

        self.encoder = OneHotEncoder(
            categories=[
                PCLASS_CATEGORIES,
                SEX_CATEGORIES,
                EMBARKED_CATEGORIES,
                CABIN_DECK_CATEGORIES,
            ],
            handle_unknown="ignore",
            sparse_output=False,
            dtype=np.float64,
        )
        self.encoder.fit(
            engineered[["Pclass", "Sex", "Embarked", "CabinDeck"]]
        )

        engineered_numeric = [
            "Age_z",
            "SibSp_z",
            "Parch_z",
            "logFare_z",
            "IsAlone",
        ]
        encoded_names = self.encoder.get_feature_names_out(
            ["Pclass", "Sex", "Embarked", "CabinDeck"]
        ).tolist()
        self.feature_names = engineered_numeric + encoded_names
        transformed = self.transform(train_raw)
        self.X_train = transformed.X
        return self

    def _impute_from_prepared(
        self, prepared: pd.DataFrame, return_counts: bool
    ) -> pd.DataFrame:
        out = prepared.copy()
        fill_counts = {
            column: int(out[column].isna().sum())
            for column in [
                "Pclass",
                "Sex",
                "Age",
                "SibSp",
                "Parch",
                "Fare",
                "Embarked",
            ]
        }

        for column in ["Pclass", "Sex", "Embarked"]:
            out[column] = out[column].fillna(self.category_modes[column])

        age_missing = out["Age"].isna()
        grouped_medians = out.apply(
            lambda row: self.age_group_medians.get(
                _group_key(row["Pclass"], row["Sex"]), self.global_age_median
            ),
            axis=1,
        ).astype(float)
        out.loc[age_missing, "Age"] = grouped_medians.loc[age_missing]
        out["Age"] = out["Age"].fillna(self.global_age_median)

        for column in ["SibSp", "Parch", "Fare"]:
            out[column] = out[column].fillna(self.numeric_medians[column])

        out["Pclass"] = out["Pclass"].astype(int)
        out["SibSp"] = out["SibSp"].round().astype(int)
        out["Parch"] = out["Parch"].round().astype(int)
        out["Age"] = out["Age"].astype(float)
        out["Fare"] = out["Fare"].astype(float)

        if return_counts:
            self._last_fill_counts = fill_counts
        return out

    @staticmethod
    def _engineer(imputed: pd.DataFrame) -> pd.DataFrame:
        out = imputed.copy()
        out["logFare"] = np.log1p(out["Fare"])
        out["IsAlone"] = (
            (out["SibSp"] + out["Parch"]) == 0
        ).astype(float)
        for column in ["Pclass", "Sex", "Embarked", "CabinDeck"]:
            out[column] = out[column].astype(str)
        return out

    def _matrix(self, engineered: pd.DataFrame) -> np.ndarray:
        numeric = self.scaler.transform(
            engineered[["Age", "SibSp", "Parch", "logFare"]]
        ).astype(np.float64)
        numeric = np.column_stack([numeric, engineered["IsAlone"].to_numpy(float)])
        categorical = self.encoder.transform(
            engineered[["Pclass", "Sex", "Embarked", "CabinDeck"]]
        ).astype(np.float64)
        matrix = np.hstack([numeric, categorical])
        if matrix.shape[1] != len(self.feature_names):
            raise AssertionError("Encoded matrix and feature-name count differ.")
        if not np.isfinite(matrix).all():
            raise AssertionError("Feature matrix contains NaN or infinity.")
        return matrix

    def transform(self, raw: pd.DataFrame, target_column: str | None = None) -> TransformResult:
        prepared = prepare_unimputed(raw)
        missing_before_fill = {
            column: int(prepared[column].isna().sum())
            for column in [
                "Pclass",
                "Sex",
                "Age",
                "SibSp",
                "Parch",
                "Fare",
                "Embarked",
            ]
        }
        imputed = self._impute_from_prepared(prepared, return_counts=True)
        fill_counts = dict(self._last_fill_counts)
        engineered = self._engineer(imputed)
        matrix = self._matrix(engineered)

        cleaned = engineered[
            [
                "Pclass",
                "Sex",
                "Age",
                "SibSp",
                "Parch",
                "Fare",
                "CabinDeck",
                "Embarked",
                "logFare",
                "IsAlone",
            ]
        ].copy()
        if target_column and target_column in raw.columns:
            cleaned.insert(0, target_column, raw[target_column].to_numpy())
        return TransformResult(
            X=matrix,
            cleaned=cleaned,
            fill_counts=fill_counts,
            missing_before_fill=missing_before_fill,
        )

    def metadata(self) -> dict[str, Any]:
        return {
            "category_modes": self.category_modes,
            "age_group_medians": self.age_group_medians,
            "global_age_median": self.global_age_median,
            "numeric_medians": self.numeric_medians,
            "train_numeric_means": dict(
                zip(
                    ["Age", "SibSp", "Parch", "logFare"],
                    self.scaler.mean_.tolist(),
                )
            ),
            "train_numeric_scales": dict(
                zip(
                    ["Age", "SibSp", "Parch", "logFare"],
                    self.scaler.scale_.tolist(),
                )
            ),
            "feature_names": self.feature_names,
            "feature_count": len(self.feature_names),
            "numeric_rules": {
                "Age": [AGE_MIN, AGE_MAX],
                "SibSp": [FAMILY_MIN, FAMILY_MAX],
                "Parch": [FAMILY_MIN, FAMILY_MAX],
                "Fare": [FARE_MIN, FARE_MAX],
            },
            "categorical_categories": {
                "Pclass": PCLASS_CATEGORIES,
                "Sex": SEX_CATEGORIES,
                "Embarked": EMBARKED_CATEGORIES,
                "CabinDeck": CABIN_DECK_CATEGORIES,
            },
        }
