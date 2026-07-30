"""Cleaning: turn a raw transaction log into a trustworthy line-item table.

The rules mirror standard practice for this dataset:

* drop cancellations (invoices prefixed with 'C', which carry negative qty);
* drop rows with no ``customer_id`` -- retention is a per-customer question;
* drop non-positive quantity or price (returns, adjustments, data errors);
* de-duplicate exact repeated line items;
* derive ``revenue = quantity * price``.

Every rule is counted and returned so the report can show what was removed and
why -- transparency a reviewer can audit.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd


@dataclass
class CleaningReport:
    """Row counts removed at each stage, for auditability."""

    start_rows: int = 0
    cancellations: int = 0
    missing_customer: int = 0
    non_positive_qty: int = 0
    non_positive_price: int = 0
    duplicates: int = 0
    end_rows: int = 0
    detail: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "start_rows": self.start_rows,
            "removed_cancellations": self.cancellations,
            "removed_missing_customer": self.missing_customer,
            "removed_non_positive_qty": self.non_positive_qty,
            "removed_non_positive_price": self.non_positive_price,
            "removed_duplicates": self.duplicates,
            "end_rows": self.end_rows,
            "retained_pct": round(100 * self.end_rows / max(self.start_rows, 1), 1),
        }


def clean_transactions(df: pd.DataFrame) -> tuple[pd.DataFrame, CleaningReport]:
    """Return (clean_line_items, report)."""
    rep = CleaningReport(start_rows=len(df))
    df = df.copy()

    df["invoice"] = df["invoice"].astype(str)
    df["invoice_date"] = pd.to_datetime(df["invoice_date"])

    is_cancel = df["invoice"].str.startswith("C")
    rep.cancellations = int(is_cancel.sum())
    df = df[~is_cancel]

    missing = df["customer_id"].isna()
    rep.missing_customer = int(missing.sum())
    df = df[~missing]

    bad_qty = df["quantity"] <= 0
    rep.non_positive_qty = int(bad_qty.sum())
    df = df[~bad_qty]

    bad_price = df["price"] <= 0
    rep.non_positive_price = int(bad_price.sum())
    df = df[~bad_price]

    before = len(df)
    df = df.drop_duplicates()
    rep.duplicates = before - len(df)

    df["customer_id"] = df["customer_id"].astype("int64")
    df["revenue"] = df["quantity"] * df["price"]

    df = df.sort_values("invoice_date").reset_index(drop=True)
    rep.end_rows = len(df)
    return df, rep
