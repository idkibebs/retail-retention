"""Plotting helpers. Each returns the saved figure path so scripts can embed it.

Kept deliberately small and dependency-light: matplotlib + seaborn only, a
consistent style, and every function writes a single PNG to ``reports/figures``.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless / CI safe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve, roc_curve

from . import config

sns.set_theme(style="whitegrid", palette="deep")


def _save(fig, name: str) -> Path:
    config.ensure_dirs()
    path = config.FIGURES_DIR / name
    fig.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return path


def revenue_over_time(line_items: pd.DataFrame) -> Path:
    monthly = (
        line_items.set_index("invoice_date")["revenue"].resample("MS").sum() / 1000
    )
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(monthly.index, monthly.values, marker="o", lw=2)
    ax.set_title("Monthly revenue")
    ax.set_ylabel("Revenue (thousands)")
    ax.set_xlabel("")
    return _save(fig, "revenue_over_time.png")


def segment_distribution(rfm_seg: pd.DataFrame) -> Path:
    order = rfm_seg["segment"].value_counts().index
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.countplot(data=rfm_seg, y="segment", order=order, ax=ax)
    ax.set_title("Customers by RFM segment")
    ax.set_xlabel("Customers")
    ax.set_ylabel("")
    return _save(fig, "rfm_segments.png")


def segment_value(rfm_seg: pd.DataFrame) -> Path:
    val = (
        rfm_seg.groupby("segment")["monetary"].sum().sort_values(ascending=True) / 1000
    )
    fig, ax = plt.subplots(figsize=(8, 4.5))
    val.plot(kind="barh", ax=ax, color=sns.color_palette("crest", len(val)))
    ax.set_title("Total revenue by segment")
    ax.set_xlabel("Revenue (thousands)")
    ax.set_ylabel("")
    return _save(fig, "segment_value.png")


def cohort_heatmap(retention: pd.DataFrame, max_periods: int = 12) -> Path:
    data = retention.iloc[:, : max_periods + 1] * 100
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(
        data, annot=True, fmt=".0f", cmap="YlGnBu", vmin=0, vmax=100,
        cbar_kws={"label": "% retained"}, ax=ax,
    )
    ax.set_title("Monthly cohort retention (%)")
    ax.set_xlabel("Months since first purchase")
    ax.set_ylabel("Acquisition cohort")
    return _save(fig, "cohort_retention.png")


def roc_pr_curves(evals: dict) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    for name, ev in evals.items():
        fpr, tpr, _ = roc_curve(ev.y_test, ev.proba)
        ax1.plot(fpr, tpr, lw=2, label=f"{name} (AUC={ev.roc_auc:.3f})")
        prec, rec, _ = precision_recall_curve(ev.y_test, ev.proba)
        ax2.plot(rec, prec, lw=2, label=f"{name} (AP={ev.pr_auc:.3f})")
    ax1.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax1.set(title="ROC curve", xlabel="False positive rate", ylabel="True positive rate")
    ax1.legend(loc="lower right")
    base = float(np.mean(next(iter(evals.values())).y_test))
    ax2.axhline(base, ls="--", color="k", alpha=0.4, label=f"baseline ({base:.2f})")
    ax2.set(title="Precision-Recall curve", xlabel="Recall", ylabel="Precision")
    ax2.legend(loc="lower left")
    return _save(fig, "roc_pr_curves.png")


def calibration_plot(evals: dict) -> Path:
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, ev in evals.items():
        frac_pos, mean_pred = calibration_curve(ev.y_test, ev.proba, n_bins=10)
        ax.plot(mean_pred, frac_pos, marker="o", lw=2, label=name)
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="perfectly calibrated")
    ax.set(title="Calibration", xlabel="Mean predicted probability",
           ylabel="Observed frequency")
    ax.legend(loc="upper left")
    return _save(fig, "calibration.png")


def feature_importance(imp: pd.DataFrame) -> Path:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.barplot(data=imp, x="importance", y="feature", ax=ax, color="#4C72B0")
    ax.errorbar(imp["importance"], range(len(imp)), xerr=imp["std"], fmt="none",
                ecolor="gray", alpha=0.6)
    ax.set_title("Permutation feature importance (ROC-AUC drop)")
    ax.set_xlabel("Mean importance")
    ax.set_ylabel("")
    return _save(fig, "feature_importance.png")
