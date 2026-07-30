"""Tiny shared helpers for the pipeline scripts."""

from __future__ import annotations

import pandas as pd

from retail_retention import config


def load_clean() -> pd.DataFrame:
    path = config.PROCESSED_DIR / "clean_transactions.csv"
    if not path.exists():
        raise FileNotFoundError(
            "clean_transactions.csv not found -- run scripts/00_get_data.py first."
        )
    return pd.read_csv(path, parse_dates=["invoice_date"])
