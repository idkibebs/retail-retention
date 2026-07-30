"""Feature engineering: RFM, cohort retention, and the churn design matrix.

The churn dataset is the part a reviewer should look at closely: it is built to
be *leak-free*. Features describe only what a customer did on or before a
``cutoff`` date; the label describes what they did strictly after it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import PARAMS


# ---------------------------------------------------------------------------
# RFM
# ---------------------------------------------------------------------------
def order_table(line_items: pd.DataFrame) -> pd.DataFrame:
    """Collapse line items to one row per invoice (an 'order')."""
    orders = (
        line_items.groupby(["customer_id", "invoice"], as_index=False)
        .agg(invoice_date=("invoice_date", "min"), order_value=("revenue", "sum"))
    )
    return orders


def compute_rfm(line_items: pd.DataFrame, snapshot_date=None) -> pd.DataFrame:
    """Recency / Frequency / Monetary table, one row per customer.

    ``recency`` = days since last order relative to ``snapshot_date``
    (default: the day after the last transaction, as is conventional).
    ``frequency`` = number of distinct orders.
    ``monetary`` = total revenue.
    """
    orders = order_table(line_items)
    if snapshot_date is None:
        snapshot_date = line_items["invoice_date"].max() + pd.Timedelta(days=1)
    snapshot_date = pd.Timestamp(snapshot_date)

    rfm = orders.groupby("customer_id").agg(
        recency=("invoice_date", lambda s: (snapshot_date - s.max()).days),
        frequency=("invoice", "count"),
        monetary=("order_value", "sum"),
    )
    rfm["avg_order_value"] = rfm["monetary"] / rfm["frequency"]
    return rfm.reset_index()


def _score_quintiles(s: pd.Series, reverse: bool = False) -> pd.Series:
    """Map a series to integer scores 1..5 by quantile (ties handled by rank)."""
    ranks = s.rank(method="first")
    try:
        q = pd.qcut(ranks, 5, labels=range(1, 6)).astype(int)
    except ValueError:  # too few distinct values
        q = pd.cut(ranks, 5, labels=range(1, 6)).astype(int)
    return (6 - q) if reverse else q


def rfm_segments(rfm: pd.DataFrame) -> pd.DataFrame:
    """Add R/F/M quintile scores and a human-readable segment label."""
    out = rfm.copy()
    out["r_score"] = _score_quintiles(out["recency"], reverse=True)  # recent = high
    out["f_score"] = _score_quintiles(out["frequency"])
    out["m_score"] = _score_quintiles(out["monetary"])
    out["rfm_score"] = out[["r_score", "f_score", "m_score"]].sum(axis=1)

    def label(row) -> str:
        r, f = row["r_score"], row["f_score"]
        if r >= 4 and f >= 4:
            return "Champions"
        if r >= 3 and f >= 3:
            return "Loyal"
        if r >= 4 and f <= 2:
            return "New / Promising"
        if r == 3:
            return "Needs Attention"
        if r <= 2 and f >= 3:
            return "At Risk"
        return "Hibernating"

    out["segment"] = out.apply(label, axis=1)
    return out


# ---------------------------------------------------------------------------
# Cohort retention
# ---------------------------------------------------------------------------
def cohort_retention(line_items: pd.DataFrame) -> pd.DataFrame:
    """Monthly acquisition-cohort retention matrix.

    Rows = the month a customer first purchased; columns = months since
    acquisition; values = share of the cohort active that month.
    """
    orders = order_table(line_items).copy()
    orders["order_month"] = orders["invoice_date"].dt.to_period("M")
    first = orders.groupby("customer_id")["order_month"].min().rename("cohort")
    orders = orders.join(first, on="customer_id")

    orders["period_index"] = (
        (orders["order_month"].dt.year - orders["cohort"].dt.year) * 12
        + (orders["order_month"].dt.month - orders["cohort"].dt.month)
    )

    counts = (
        orders.groupby(["cohort", "period_index"])["customer_id"]
        .nunique()
        .reset_index()
    )
    matrix = counts.pivot(index="cohort", columns="period_index", values="customer_id")
    cohort_sizes = matrix[0]
    retention = matrix.divide(cohort_sizes, axis=0)
    retention.index = retention.index.astype(str)
    return retention


# ---------------------------------------------------------------------------
# Churn / repeat-purchase design matrix
# ---------------------------------------------------------------------------
def make_churn_dataset(
    line_items: pd.DataFrame,
    horizon_days: int = PARAMS.horizon_days,
    min_observation_days: int = PARAMS.min_observation_days,
):
    """Build a leak-free supervised dataset for repeat-purchase prediction.

    Returns ``(X, y, meta)`` where:

    * ``cutoff`` = last_transaction_date - ``horizon_days``;
    * features are computed from orders on/before ``cutoff``;
    * ``y`` = 1 if the customer ordered again in ``(cutoff, cutoff + horizon]``;
    * only customers first seen at least ``min_observation_days`` before the
      cutoff are included (so every customer has an observable history).
    """
    orders = order_table(line_items).copy()
    max_date = orders["invoice_date"].max()
    cutoff = max_date - pd.Timedelta(days=horizon_days)

    past = orders[orders["invoice_date"] <= cutoff]
    future = orders[orders["invoice_date"] > cutoff]

    # Eligible customers: enough observable history before the cutoff.
    first_order = past.groupby("customer_id")["invoice_date"].min()
    eligible = first_order[(cutoff - first_order).dt.days >= min_observation_days].index
    past = past[past["customer_id"].isin(eligible)]

    g = past.groupby("customer_id")
    feats = pd.DataFrame(
        {
            "recency_days": (cutoff - g["invoice_date"].max()).dt.days,
            "tenure_days": (cutoff - g["invoice_date"].min()).dt.days,
            "frequency": g["invoice"].count(),
            "monetary": g["order_value"].sum(),
            "avg_order_value": g["order_value"].mean(),
            "max_order_value": g["order_value"].max(),
        }
    )
    # Purchases-per-active-month: activity rate normalised by tenure.
    feats["orders_per_month"] = feats["frequency"] / (
        feats["tenure_days"].clip(lower=1) / 30.0
    )
    feats = feats.replace([np.inf, -np.inf], np.nan).fillna(0.0)

    repurchasers = set(future["customer_id"].unique())
    y = feats.index.to_series().isin(repurchasers).astype(int)
    y.index = feats.index

    meta = {
        "cutoff": cutoff,
        "horizon_days": horizon_days,
        "n_customers": len(feats),
        "positive_rate": float(y.mean()),
        "feature_names": list(feats.columns),
    }
    return feats, y, meta
