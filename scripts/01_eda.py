"""Step 1 - exploratory data analysis figures and headline numbers."""

from __future__ import annotations

import json

from pipeline_utils import load_clean

from retail_retention import config, plots


def main() -> None:
    df = load_clean()

    n_orders = df["invoice"].nunique()
    summary = {
        "n_line_items": int(len(df)),
        "n_orders": int(n_orders),
        "n_customers": int(df["customer_id"].nunique()),
        "n_products": int(df["stock_code"].nunique()),
        "n_countries": int(df["country"].nunique()),
        "date_min": str(df["invoice_date"].min().date()),
        "date_max": str(df["invoice_date"].max().date()),
        "total_revenue": round(float(df["revenue"].sum()), 2),
        "avg_order_value": round(float(df.groupby("invoice")["revenue"].sum().mean()), 2),
        "top_country_share": round(
            float(df.groupby("country")["revenue"].sum().max() / df["revenue"].sum()), 3
        ),
    }
    (config.PROCESSED_DIR / "eda_summary.json").write_text(json.dumps(summary, indent=2))

    p = plots.revenue_over_time(df)
    print(f"[01] EDA summary written; revenue figure -> {p.name}")
    for k, v in summary.items():
        print(f"       {k}: {v}")


if __name__ == "__main__":
    main()
