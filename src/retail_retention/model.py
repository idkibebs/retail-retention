"""Repeat-purchase (churn) model: pipelines, training and evaluation.

Two models are compared:

* **Logistic regression** -- an interpretable, well-calibrated baseline.
* **Gradient boosting** (HistGradientBoosting) -- captures non-linear
  interactions between RFM features.

Both are wrapped in a scikit-learn ``Pipeline`` with scaling where relevant so
they can be persisted and reused without surprises.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import PARAMS


def build_pipelines() -> dict[str, Pipeline]:
    """Return the named model pipelines to compare."""
    return {
        "logistic_regression": Pipeline(
            [
                ("scale", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
            ]
        ),
        "gradient_boosting": Pipeline(
            [("clf", HistGradientBoostingClassifier(random_state=PARAMS.random_seed))]
        ),
    }


@dataclass
class Evaluation:
    name: str
    roc_auc: float
    pr_auc: float
    f1: float
    brier: float
    y_test: np.ndarray
    proba: np.ndarray

    def summary(self) -> dict:
        return {
            "model": self.name,
            "roc_auc": round(self.roc_auc, 4),
            "pr_auc": round(self.pr_auc, 4),
            "f1": round(self.f1, 4),
            "brier": round(self.brier, 4),
        }


def train_and_evaluate(X: pd.DataFrame, y: pd.Series):
    """Train every pipeline on a stratified split and evaluate on held-out data.

    Returns ``(fitted_models, evaluations, split)`` where ``split`` carries the
    train/test frames for downstream reporting.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=PARAMS.test_size,
        random_state=PARAMS.random_seed,
        stratify=y,
    )

    fitted: dict[str, Pipeline] = {}
    evals: dict[str, Evaluation] = {}
    for name, pipe in build_pipelines().items():
        pipe.fit(X_train, y_train)
        proba = pipe.predict_proba(X_test)[:, 1]
        pred = (proba >= 0.5).astype(int)
        evals[name] = Evaluation(
            name=name,
            roc_auc=roc_auc_score(y_test, proba),
            pr_auc=average_precision_score(y_test, proba),
            f1=f1_score(y_test, pred),
            brier=brier_score_loss(y_test, proba),
            y_test=y_test.to_numpy(),
            proba=proba,
        )
        fitted[name] = pipe

    split = {"X_train": X_train, "X_test": X_test, "y_train": y_train, "y_test": y_test}
    return fitted, evals, split


def permutation_importance_frame(model: Pipeline, X_test, y_test) -> pd.DataFrame:
    """Model-agnostic feature importance via permutation on the test set."""
    from sklearn.inspection import permutation_importance

    result = permutation_importance(
        model, X_test, y_test, n_repeats=10, random_state=PARAMS.random_seed, scoring="roc_auc"
    )
    return (
        pd.DataFrame(
            {"feature": X_test.columns, "importance": result.importances_mean,
             "std": result.importances_std}
        )
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )


def expected_clv(
    rfm: pd.DataFrame, proba: pd.Series, horizon_periods: float = 1.0
) -> pd.DataFrame:
    """A simple, transparent predictive CLV proxy.

    ``expected_value = P(repeat) * avg_order_value * expected_future_orders``.
    This is deliberately a first-order estimate (not BG/NBD) -- easy to explain
    to a stakeholder and good enough to rank customers for retention spend.
    """
    df = rfm.set_index("customer_id").copy()
    df = df.join(proba.rename("p_repeat"), how="inner")
    df["expected_future_orders"] = df["p_repeat"] * horizon_periods
    df["predicted_clv"] = df["expected_future_orders"] * df["avg_order_value"]
    return df.sort_values("predicted_clv", ascending=False).reset_index()
