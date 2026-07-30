"""Step 3 - train and evaluate the repeat-purchase model; score CLV."""

from __future__ import annotations

import json
import pickle

import pandas as pd

from pipeline_utils import load_clean

from retail_retention import config, features, model, plots


def main() -> None:
    df = load_clean()
    X, y, meta = features.make_churn_dataset(df)

    fitted, evals, split = model.train_and_evaluate(X, y)

    metrics = [ev.summary() for ev in evals.values()]
    best_name = max(evals, key=lambda k: evals[k].roc_auc)
    print(f"[03] model comparison (best = {best_name}):")
    for m in metrics:
        print(f"       {m}")

    plots.roc_pr_curves(evals)
    plots.calibration_plot(evals)

    imp = model.permutation_importance_frame(
        fitted[best_name], split["X_test"], split["y_test"]
    )
    imp.to_csv(config.PROCESSED_DIR / "feature_importance.csv", index=False)
    plots.feature_importance(imp)

    # Predicted CLV for every eligible customer, using the best model.
    proba_all = pd.Series(
        fitted[best_name].predict_proba(X)[:, 1], index=X.index, name="p_repeat"
    )
    rfm = features.compute_rfm(df)
    clv = model.expected_clv(rfm[rfm["customer_id"].isin(X.index)], proba_all)
    clv.to_csv(config.PROCESSED_DIR / "predicted_clv.csv", index=False)

    results = {
        "best_model": best_name,
        "metrics": metrics,
        "positive_rate": round(meta["positive_rate"], 4),
        "n_customers": meta["n_customers"],
        "top_importance": imp.iloc[0]["feature"],
        "clv_top10_share": round(
            float(clv["predicted_clv"].head(int(0.1 * len(clv))).sum()
                  / clv["predicted_clv"].sum()), 3
        ),
    }
    (config.PROCESSED_DIR / "model_results.json").write_text(json.dumps(results, indent=2))

    with open(config.PROCESSED_DIR / "best_model.pkl", "wb") as fh:
        pickle.dump(fitted[best_name], fh)
    print(f"[03] wrote model_results.json and best_model.pkl "
          f"(top-10% customers hold {results['clv_top10_share']:.0%} of predicted CLV)")


if __name__ == "__main__":
    main()
