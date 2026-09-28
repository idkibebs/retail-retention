# Retail Retention & Customer Lifetime Value

**An end-to-end analytics project: from a raw online-retail transaction log to a
leak-free repeat-purchase model and a ranked list of customers to retain.**

![CI](https://github.com/Kevin-Abdallah/retail-retention/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)
[![Live demo](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://retail-retention-kevin.streamlit.app)

🔗 **[Try the live dashboard](https://retail-retention-kevin.streamlit.app)** — explore segments and cohorts, and score a customer's repeat-purchase probability in real time.

> Built on the [UCI *Online Retail II*](https://archive.ics.uci.edu/dataset/502/online+retail+ii)
> dataset (≈1.07M transactions from a UK online retailer, 2009–2011). The whole
> pipeline also runs on a bundled **synthetic** generator, so it works offline
> and in CI with a single flag.

---

## TL;DR — what this shows

**1,473 customers — 25% of the base — drive £12.0M of £17.4M in revenue (69%).**
This project finds them, predicts who will buy again in the next 90 days, and
ranks who is worth spending retention budget on.

- **Clean data engineering:** 1,067,371 raw line items → **779,425** trustworthy
  ones (73% retained), with every removed row *counted and explained*.
- **Segmentation:** RFM scoring sorts customers into behavioural segments —
  Champions, Loyal, Needs Attention, At Risk, Hibernating — so the revenue
  concentration above is something you can act on, not just observe.
- **A model with a defensible design:** predict whether a customer buys again in
  the next 90 days using *only* history before a cutoff date — a **time-aware,
  leak-free** setup. Best model **ROC-AUC 0.81 / PR-AUC 0.77**, well calibrated.
- **A business decision, not just a metric:** a transparent CLV score ranks
  customers so that the **top 10% (holding ~42% of predicted future value)** can
  be targeted for retention spend.

| Model | ROC-AUC | PR-AUC | F1 | Brier |
|---|---|---|---|---|
| Logistic regression | **0.806** | **0.772** | 0.706 | 0.179 |
| Gradient boosting | 0.800 | 0.768 | 0.662 | 0.180 |

*(Numbers above are from a real-data run; `reports/REPORT.md` is regenerated
automatically each run.)*

---

## The question

Retention beats acquisition on cost, but "who is about to lapse, and who is
worth keeping?" is usually answered with gut feel. This project answers it with
data, in four moves:

1. **Explore** — where does revenue come from, and how is it trending?
2. **Segment** — group customers by Recency, Frequency, Monetary value (RFM).
3. **Predict** — model each customer's probability of buying again.
4. **Prioritise** — rank customers by predicted lifetime value.

## Results at a glance

| Monthly revenue | Cohort retention |
|---|---|
| ![Revenue](reports/figures/revenue_over_time.png) | ![Cohorts](reports/figures/cohort_retention.png) |

| RFM segments | Model performance |
|---|---|
| ![Segments](reports/figures/segment_value.png) | ![ROC / PR](reports/figures/roc_pr_curves.png) |

The **cohort heatmap** exposes the core retention problem: average month-1
retention is only **~21%** — most first-time buyers never come back — which is
exactly why identifying the ones who *will* is valuable.

## The part worth reviewing: a leak-free model

The most common mistake in churn/repeat-purchase modelling is target leakage —
letting information from the prediction window sneak into the features. The
design here avoids it deliberately (`src/retail_retention/features.py`):

- Pick a **cutoff** = `last_transaction_date − horizon` (90 days).
- **Features** are computed *only* from orders on or before the cutoff.
- The **label** is whether the customer ordered *strictly after* the cutoff.
- Only customers with enough observable history pre-cutoff are included.

A test (`tests/test_features.py::test_churn_dataset_has_no_leakage`)
independently reconstructs the label and asserts it matches — leakage protection
that's actually *checked*, not just claimed.

## Repository structure

```
retail-retention/
├── src/retail_retention/      # the library (importable, tested)
│   ├── config.py              #   paths + modelling parameters
│   ├── data.py                #   real download + synthetic generator + loader
│   ├── clean.py               #   auditable cleaning with a removal report
│   ├── features.py            #   RFM, cohorts, leak-free churn dataset
│   ├── model.py               #   pipelines, evaluation, CLV
│   └── plots.py               #   figure helpers
├── scripts/                   # numbered, runnable pipeline (00 → 04)
│   ├── run_all.py             #   one command to run everything
│   └── demo_predict.py        #   live scoring demo
├── app/
│   └── streamlit_app.py       # interactive dashboard + live scorer
├── notebooks/
│   └── 01_walkthrough.ipynb   # executed narrative tour
├── tests/                     # pytest suite (data, cleaning, features, model)
├── reports/
│   ├── REPORT.md              # auto-generated results report
│   └── figures/               # committed PNGs (render on GitHub)
└── .github/workflows/ci.yml   # tests + synthetic pipeline smoke test
```

## Quickstart

```bash
# 1. install
pip install -e ".[dev]"          # or: pip install -r requirements.txt

# 2. run the whole thing (downloads real data if reachable, else synthetic)
python scripts/run_all.py --source auto

# offline / deterministic:
python scripts/run_all.py --source synthetic

# 3. tests
pytest -q
```

Outputs land in `data/processed/` (tables, metrics, the pickled model) and
`reports/` (figures + `REPORT.md`). On macOS/Linux, `make pipeline`,
`make test`, and `make synthetic` wrap the same commands.

> **Windows note:** everything above is plain `python …`; no `make` required.

## Live interactive demo

An interactive Streamlit dashboard turns the model into something you can *use*:
KPIs, the revenue trend, RFM segment mix, a cohort-retention heatmap, a
top-customers-by-predicted-value table, and a **live scorer** — move the sliders
for a customer's recency / frequency / spend and watch the repeat-purchase
probability and predicted value update in real time.

```bash
pip install -e ".[app]"
python scripts/run_all.py --source auto     # produce data + trained model first
streamlit run app/streamlit_app.py          # open http://localhost:8501
```

Two headless demos are included for a quick look without a browser:

```bash
python scripts/demo_predict.py   # score three customer archetypes from the trained model
python scripts/demo_app.py       # run the whole app end-to-end and drive the scorer
```

Sample live-scoring output:

```
Loyal (recency 7d, 25 orders, £6000)   -> P(repeat)= 94%   value=£225
Average (recency 60d, 6 orders, £900)  -> P(repeat)= 66%   value=£99
At risk (recency 300d, 2 orders, £120) -> P(repeat)= 27%   value=£16
```

## Design notes

- **Real *and* synthetic from one interface.** `data.load_transactions(source=…)`
  hides the difference. The synthetic generator injects the same messiness
  (cancellations, guest checkouts, bad prices) the cleaner removes, so tests and
  CI exercise the real code paths without a network dependency.
- **Reproducible.** Fixed seeds; the notebook is generated from source
  (`notebooks/build_notebook.py`) so it can't drift from the library.
- **Interpretable by default.** Logistic regression is kept as a first-class
  model, permutation importance is model-agnostic, and the CLV formula is a
  one-liner a stakeholder can follow.

## What I'd do next

- Add a **BG/NBD + Gamma-Gamma** probabilistic CLV model to compare against the
  simple proxy.
- **Hyperparameter search** with time-series-aware cross-validation.
- Threshold selection driven by an explicit **cost matrix** (cost of a retention
  offer vs. value of a retained customer).
- Package the scored output behind a small **FastAPI** endpoint.

## About this project

I'm a mathematician (M.Sc., UQAM — algebraic combinatorics / operad theory)
moving into data science. This repo reflects the transition: the rigor I care
about from pure math — precise definitions, no hand-waving, claims you can check
— applied to a concrete business problem. The leak-free experimental design and
the tested, auditable data cleaning are where that shows up most.

## License

MIT — see [LICENSE](LICENSE). The *Online Retail II* dataset is © its authors,
distributed via the UCI Machine Learning Repository.
