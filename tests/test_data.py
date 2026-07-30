from __future__ import annotations

from retail_retention import config, data


def test_synthetic_schema(raw_transactions):
    assert list(raw_transactions.columns) == config.COLUMNS
    assert len(raw_transactions) > 0


def test_synthetic_is_deterministic():
    a = data.generate_synthetic(n_customers=50, seed=1)
    b = data.generate_synthetic(n_customers=50, seed=1)
    # Same seed -> identical data.
    assert a.equals(b)
    c = data.generate_synthetic(n_customers=50, seed=2)
    assert not a.equals(c)


def test_synthetic_contains_messiness(raw_transactions):
    # The generator injects the messiness the cleaner is meant to remove.
    assert raw_transactions["invoice"].str.startswith("C").any()  # cancellations
    assert raw_transactions["customer_id"].isna().any()           # guest checkouts
    assert (raw_transactions["price"] <= 0).any()                 # bad prices
