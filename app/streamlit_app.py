"""Interactive retention dashboard.

    streamlit run app/streamlit_app.py

Loads the cleaned transactions and the trained repeat-purchase model, then lets
you explore segments and cohorts and score a hypothetical customer live.
Falls back to generating synthetic data if no processed data is on disk, so the
demo always runs.
"""

from __future__ import annotations

import pickle

import numpy as np
import pandas as pd
import streamlit as st

from retail_retention import clean, config, data, features, model

st.set_page_config(page_title="Retail Retention", page_icon="🛒", layout="wide")

FEATURES = [
    "recency_days", "tenure_days", "frequency", "monetary",
    "avg_order_value", "max_order_value", "orders_per_month",
]


# ---------------------------------------------------------------------------
# Cached data / model loaders
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner="Loading transactions…")
def load_clean() -> tuple[pd.DataFrame, str]:
    path = config.PROCESSED_DIR / "clean_transactions.csv"
    if path.exists():
        return pd.read_csv(path, parse_dates=["invoice_date"]), "processed cache (real data)"
    df, _ = clean.clean_transactions(data.generate_synthetic())
    return df, "synthetic fallback"


@st.cache_resource(show_spinner="Preparing model…")
def load_model(_df: pd.DataFrame):
    path = config.PROCESSED_DIR / "best_model.pkl"
    if path.exists():
        with open(path, "rb") as fh:
            return pickle.load(fh), "loaded from disk"
    X, y, _ = features.make_churn_dataset(_df)
    fitted, evals, _ = model.train_and_evaluate(X, y)
    best = max(evals, key=lambda k: evals[k].roc_auc)
    return fitted[best], "trained live"


@st.cache_data(show_spinner="Computing segments & cohorts…")
def analytics(_df: pd.DataFrame):
    rfm = features.rfm_segments(features.compute_rfm(_df))
    retention = features.cohort_retention(_df)
    monthly = _df.set_index("invoice_date")["revenue"].resample("MS").sum()
    return rfm, retention, monthly


# ---------------------------------------------------------------------------
# Load
# ---------------------------------------------------------------------------
df, source = load_clean()
mdl, model_state = load_model(df)
rfm, retention, monthly = analytics(df)

st.title("🛒 Retail Retention & Customer Lifetime Value")
st.caption(
    f"Data: **{source}** · Model: **{model_state}** · "
    f"{df['invoice_date'].min().date()} → {df['invoice_date'].max().date()}"
)

# ---------------------------------------------------------------------------
# KPI row
# ---------------------------------------------------------------------------
c1, c2, c3, c4 = st.columns(4)
c1.metric("Customers", f"{df['customer_id'].nunique():,}")
c2.metric("Orders", f"{df['invoice'].nunique():,}")
c3.metric("Revenue", f"£{df['revenue'].sum()/1e6:,.1f}M")
c4.metric("Avg order value", f"£{df.groupby('invoice')['revenue'].sum().mean():,.0f}")

st.divider()

# ---------------------------------------------------------------------------
# Trends + segments
# ---------------------------------------------------------------------------
left, right = st.columns([1.1, 1])
with left:
    st.subheader("Monthly revenue")
    st.line_chart(monthly.rename("revenue"))
with right:
    st.subheader("Revenue by RFM segment")
    seg = (rfm.groupby("segment")["monetary"].sum().sort_values(ascending=False) / 1e6)
    st.bar_chart(seg.rename("£M"))

st.subheader("Cohort retention (%)")
st.caption("Share of each monthly acquisition cohort still active in later months.")
ret = (retention.iloc[:, :13] * 100).round(0)
st.dataframe(
    ret.style.background_gradient(cmap="YlGnBu", axis=None).format("{:.0f}"),
    use_container_width=True,
)

st.divider()

# ---------------------------------------------------------------------------
# Live scorer
# ---------------------------------------------------------------------------
st.subheader("🎯 Score a customer live")
st.caption("Adjust a customer's behaviour and watch the repeat-purchase model respond.")

sc1, sc2 = st.columns([1, 1])
with sc1:
    recency = st.slider("Days since last order", 1, 365, 20)
    frequency = st.slider("Number of orders", 1, 40, 8)
    tenure = st.slider("Tenure (days since first order)", 30, 730, 400)
    monetary = st.slider("Total spend (£)", 20, 10000, 1800, step=20)

avg_order = monetary / frequency
feat = pd.DataFrame([{
    "recency_days": recency,
    "tenure_days": tenure,
    "frequency": frequency,
    "monetary": monetary,
    "avg_order_value": avg_order,
    "max_order_value": avg_order * 1.8,
    "orders_per_month": frequency / max(tenure / 30.0, 1e-6),
}])[FEATURES]

p = float(mdl.predict_proba(feat)[:, 1][0])
clv = p * avg_order

with sc2:
    st.metric("P(buys again in 90 days)", f"{p:.0%}")
    st.progress(min(max(p, 0.0), 1.0))
    st.metric("Predicted next-window value", f"£{clv:,.0f}")
    verdict = ("🟢 High retention likelihood" if p >= 0.6
               else "🟡 On the fence — worth a nudge" if p >= 0.35
               else "🔴 At risk — prioritise win-back")
    st.write(verdict)

st.divider()

# ---------------------------------------------------------------------------
# Top customers by predicted value
# ---------------------------------------------------------------------------
st.subheader("Top customers by predicted value")
rfm_feat = features.compute_rfm(df)
X, _, _ = features.make_churn_dataset(df)
proba_all = pd.Series(mdl.predict_proba(X)[:, 1], index=X.index, name="p_repeat")
clv_tbl = model.expected_clv(rfm_feat[rfm_feat["customer_id"].isin(X.index)], proba_all)
st.dataframe(
    clv_tbl.head(15)[["customer_id", "p_repeat", "frequency", "monetary",
                      "avg_order_value", "predicted_clv"]]
    .style.format({"p_repeat": "{:.0%}", "monetary": "£{:,.0f}",
                   "avg_order_value": "£{:,.0f}", "predicted_clv": "£{:,.0f}"}),
    use_container_width=True, hide_index=True,
)
