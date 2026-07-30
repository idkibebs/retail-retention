"""Step 2 - RFM segmentation, cohort retention, and the churn design matrix."""

from __future__ import annotations

import json

from pipeline_utils import load_clean

from retail_retention import config, features, plots


def main() -> None:
    df = load_clean()

    # --- RFM + segments ---------------------------------------------------
    rfm = features.compute_rfm(df)
    rfm_seg = features.rfm_segments(rfm)
    rfm_seg.to_csv(config.PROCESSED_DIR / "rfm_segments.csv", index=False)
    plots.segment_distribution(rfm_seg)
    plots.segment_value(rfm_seg)

    seg_table = (
        rfm_seg.groupby("segment")
        .agg(customers=("customer_id", "count"),
             revenue=("monetary", "sum"),
             avg_recency=("recency", "mean"),
             avg_frequency=("frequency", "mean"))
        .round(1)
        .sort_values("revenue", ascending=False)
    )
    seg_table.to_csv(config.PROCESSED_DIR / "segment_table.csv")

    # --- Cohort retention -------------------------------------------------
    retention = features.cohort_retention(df)
    retention.to_csv(config.PROCESSED_DIR / "cohort_retention.csv")
    plots.cohort_heatmap(retention)

    # Average month-1 retention across cohorts with a month-1 value.
    m1 = retention[1].dropna().mean() if 1 in retention.columns else float("nan")

    # --- Churn dataset ----------------------------------------------------
    X, y, meta = features.make_churn_dataset(df)
    X.assign(repurchased=y).to_csv(config.PROCESSED_DIR / "churn_dataset.csv")
    meta_out = {**meta, "cutoff": str(meta["cutoff"].date()), "avg_month1_retention": round(float(m1), 3)}
    (config.PROCESSED_DIR / "churn_meta.json").write_text(json.dumps(meta_out, indent=2))

    print(f"[02] segments -> {len(rfm_seg):,} customers across {rfm_seg['segment'].nunique()} segments")
    print(f"[02] churn dataset -> {meta['n_customers']:,} customers, "
          f"positive rate {meta['positive_rate']:.1%}, cutoff {meta_out['cutoff']}")


if __name__ == "__main__":
    main()
