"""Live scoring demo: load the trained model and score customer archetypes.

Run after the pipeline has produced `data/processed/best_model.pkl`:
    python scripts/demo_predict.py
"""

from __future__ import annotations

import pickle

import pandas as pd

from retail_retention import config, features

FEATURES = [
    "recency_days", "tenure_days", "frequency", "monetary",
    "avg_order_value", "max_order_value", "orders_per_month",
]

# Three hand-built customer archetypes (feature values in the model's units).
ARCHETYPES = {
    "Loyal regular  (bought last week, 20 orders)": {
        "recency_days": 7, "tenure_days": 600, "frequency": 20, "monetary": 6000,
        "avg_order_value": 300, "max_order_value": 900, "orders_per_month": 1.0,
    },
    "Lapsing        (last order 5 months ago, 4 orders)": {
        "recency_days": 150, "tenure_days": 500, "frequency": 4, "monetary": 700,
        "avg_order_value": 175, "max_order_value": 320, "orders_per_month": 0.24,
    },
    "One-time buyer (single order 8 months ago)": {
        "recency_days": 240, "tenure_days": 240, "frequency": 1, "monetary": 45,
        "avg_order_value": 45, "max_order_value": 45, "orders_per_month": 0.12,
    },
}


def main() -> None:
    with open(config.PROCESSED_DIR / "best_model.pkl", "rb") as fh:
        model = pickle.load(fh)

    X = pd.DataFrame(ARCHETYPES).T[FEATURES]
    proba = model.predict_proba(X)[:, 1]

    print("Live repeat-purchase scoring (next-90-day window)\n" + "-" * 62)
    for name, p, aov in zip(ARCHETYPES, proba, X["avg_order_value"]):
        clv = p * aov  # expected next-window value = P(repeat) x avg order value
        bar = "#" * int(round(p * 30))
        print(f"{name:52s}")
        print(f"    P(buys again): {p:5.1%}  {bar}")
        print(f"    predicted next-window value: {clv:7.2f}\n")


if __name__ == "__main__":
    main()
