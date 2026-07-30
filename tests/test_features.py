from __future__ import annotations

import pandas as pd

from retail_retention import features


def test_rfm_one_row_per_customer(clean_transactions):
    rfm = features.compute_rfm(clean_transactions)
    assert rfm["customer_id"].is_unique
    assert (rfm["recency"] >= 0).all()
    assert (rfm["frequency"] >= 1).all()
    assert (rfm["monetary"] > 0).all()


def test_rfm_segments_scores_in_range(clean_transactions):
    seg = features.rfm_segments(features.compute_rfm(clean_transactions))
    for col in ("r_score", "f_score", "m_score"):
        assert seg[col].between(1, 5).all()
    assert seg["segment"].notna().all()


def test_cohort_retention_period_zero_is_full(clean_transactions):
    ret = features.cohort_retention(clean_transactions)
    # By construction every cohort is 100% active in its own acquisition month.
    assert (ret[0].dropna() == 1.0).all()
    # Retention never exceeds 1.
    assert (ret.fillna(0) <= 1.0 + 1e-9).all().all()


def test_churn_dataset_has_no_leakage(clean_transactions):
    """Labels must come strictly after the cutoff; features strictly on/before."""
    X, y, meta = features.make_churn_dataset(clean_transactions, horizon_days=90)
    cutoff = meta["cutoff"]

    orders = features.order_table(clean_transactions)
    # Recompute the label independently and confirm it matches.
    future = orders[orders["invoice_date"] > cutoff]
    repurchasers = set(future["customer_id"].unique())
    expected = X.index.to_series().isin(repurchasers).astype(int)
    assert (expected.values == y.values).all()

    assert X.index.equals(y.index)
    assert 0.0 < meta["positive_rate"] < 1.0
    assert (X >= 0).all().all()  # engineered features are non-negative


def test_churn_features_present(clean_transactions):
    X, _, meta = features.make_churn_dataset(clean_transactions)
    for f in ("recency_days", "frequency", "monetary", "orders_per_month"):
        assert f in X.columns
    assert isinstance(meta["cutoff"], pd.Timestamp)
