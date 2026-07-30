"""Shared fixtures: a small deterministic synthetic dataset."""

from __future__ import annotations

import pytest

from retail_retention import clean, data


@pytest.fixture(scope="session")
def raw_transactions():
    return data.generate_synthetic(n_customers=300, seed=7)


@pytest.fixture(scope="session")
def clean_transactions(raw_transactions):
    df, _ = clean.clean_transactions(raw_transactions)
    return df
