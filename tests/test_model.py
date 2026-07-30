from __future__ import annotations

import numpy as np

from retail_retention import features, model


def test_pipelines_build():
    pipes = model.build_pipelines()
    assert "logistic_regression" in pipes
    assert "gradient_boosting" in pipes


def test_train_and_evaluate_produces_valid_probabilities(clean_transactions):
    X, y, _ = features.make_churn_dataset(clean_transactions)
    fitted, evals, split = model.train_and_evaluate(X, y)

    for ev in evals.values():
        assert 0.0 <= ev.roc_auc <= 1.0
        assert np.all((ev.proba >= 0) & (ev.proba <= 1))
    # Both models should beat a coin flip on this signal-rich synthetic data.
    assert max(ev.roc_auc for ev in evals.values()) > 0.6


def test_expected_clv_is_ranked(clean_transactions):
    import pandas as pd

    X, y, _ = features.make_churn_dataset(clean_transactions)
    fitted, evals, _ = model.train_and_evaluate(X, y)
    best = max(evals, key=lambda k: evals[k].roc_auc)
    proba = pd.Series(fitted[best].predict_proba(X)[:, 1], index=X.index)

    rfm = features.compute_rfm(clean_transactions)
    clv = model.expected_clv(rfm[rfm["customer_id"].isin(X.index)], proba)
    assert "predicted_clv" in clv.columns
    assert clv["predicted_clv"].is_monotonic_decreasing  # returned sorted desc
