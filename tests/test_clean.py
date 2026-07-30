from __future__ import annotations

from retail_retention import clean


def test_clean_removes_bad_rows(clean_transactions):
    df = clean_transactions
    assert not df["invoice"].str.startswith("C").any()
    assert df["customer_id"].notna().all()
    assert (df["quantity"] > 0).all()
    assert (df["price"] > 0).all()


def test_revenue_is_computed(clean_transactions):
    df = clean_transactions
    assert "revenue" in df.columns
    assert (df["revenue"] == df["quantity"] * df["price"]).all()


def test_report_counts_add_up(raw_transactions):
    df, rep = clean.clean_transactions(raw_transactions)
    d = rep.as_dict()
    assert d["start_rows"] == len(raw_transactions)
    assert d["end_rows"] == len(df)
    assert 0 < d["end_rows"] < d["start_rows"]
    assert d["retained_pct"] <= 100


def test_customer_id_is_integer(clean_transactions):
    assert clean_transactions["customer_id"].dtype.kind == "i"
