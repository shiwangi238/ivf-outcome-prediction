"""Model zoo, cross-validated evaluation and reporting."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

TARGET = "live_birth"


def split_features(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    feats = [c for c in df.columns if c != TARGET]
    categorical = [c for c in feats if not pd.api.types.is_numeric_dtype(df[c])]
    return [c for c in feats if c not in categorical], categorical


def build_models(numeric: list[str], categorical: list[str]) -> dict[str, Pipeline]:
    onehot = OneHotEncoder(handle_unknown="ignore")
    # Clinicians reason in terms of age-specific risk; splines let the linear model
    # capture the non-linear age curve while staying interpretable.
    spline_cols = [c for c in ("age",) if c in numeric]
    linear_pre = ColumnTransformer([
        ("age_spline", SplineTransformer(n_knots=5, degree=3), spline_cols),
        ("num", StandardScaler(), [c for c in numeric if c not in spline_cols]),
        ("cat", onehot, categorical),
    ])
    tree_pre = ColumnTransformer([("num", "passthrough", numeric), ("cat", onehot, categorical)],
                                 sparse_threshold=0)
    return {
        "logistic_age_only": Pipeline([
            ("pre", ColumnTransformer([("age", SplineTransformer(n_knots=5), ["age"])])),
            ("clf", LogisticRegression(max_iter=1000)),
        ]),
        "logistic_spline": Pipeline([("pre", linear_pre), ("clf", LogisticRegression(max_iter=2000))]),
        "gradient_boosting": Pipeline([
            ("pre", tree_pre),
            ("clf", CalibratedClassifierCV(
                HistGradientBoostingClassifier(learning_rate=0.05, max_iter=300, max_leaf_nodes=15,
                                               l2_regularization=1.0, random_state=0),
                method="isotonic", cv=3)),
        ]),
    }


def expected_calibration_error(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    edges = np.quantile(p, np.linspace(0, 1, bins + 1))
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, bins - 1)
    return float(sum(abs(y[idx == b].mean() - p[idx == b].mean()) * (idx == b).mean()
                     for b in range(bins) if (idx == b).any()))


def score(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    return {
        "roc_auc": roc_auc_score(y, p),
        "pr_auc": average_precision_score(y, p),
        "brier": brier_score_loss(y, p),
        "ece": expected_calibration_error(y, p),
    }


def evaluate(df: pd.DataFrame, folds: int = 5, seed: int = 0) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Stratified k-fold CV on the development split; returns metrics and out-of-fold predictions."""
    numeric, categorical = split_features(df)
    X, y = df.drop(columns=TARGET), df[TARGET].to_numpy()
    cv = StratifiedKFold(folds, shuffle=True, random_state=seed)
    rows, oof = [], {}
    for name, model in build_models(numeric, categorical).items():
        p = cross_val_predict(model, X, y, cv=cv, method="predict_proba")[:, 1]
        oof[name] = p
        rows.append({"model": name, **score(y, p)})
    rows.append({"model": "prevalence_baseline", **score(y, np.full_like(y, y.mean(), dtype=float))})
    return pd.DataFrame(rows).set_index("model").round(4), oof


def holdout_report(df: pd.DataFrame, model_name: str = "gradient_boosting", seed: int = 0):
    """Fit on 80%, report on an untouched 20% test split, with permutation importance."""
    numeric, categorical = split_features(df)
    X, y = df.drop(columns=TARGET), df[TARGET]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)
    model = build_models(numeric, categorical)[model_name].fit(Xtr, ytr)
    p = model.predict_proba(Xte)[:, 1]
    imp = permutation_importance(model, Xte, yte, scoring="roc_auc", n_repeats=5, random_state=seed)
    importance = pd.Series(imp.importances_mean, index=X.columns).sort_values(ascending=False)
    return model, score(yte.to_numpy(), p), importance, (yte.to_numpy(), p)


def age_band_performance(df: pd.DataFrame, p: np.ndarray) -> pd.DataFrame:
    """Observed vs predicted live-birth rate per age band: subgroup calibration check."""
    bands = pd.cut(df["age"], [0, 34, 37, 39, 42, 99], labels=["<35", "35-37", "38-39", "40-42", "43+"])
    out = pd.DataFrame({"band": bands, "y": df[TARGET].to_numpy(), "p": p})
    return out.groupby("band", observed=True).agg(n=("y", "size"), observed=("y", "mean"), predicted=("p", "mean")).round(3)


__all__ = ["evaluate", "holdout_report", "age_band_performance", "calibration_curve", "score"]
