"""Data acquisition: real UCI download with a realistic synthetic fallback.

Two ways to get transactions:

* ``source="real"``    -> download & cache the UCI Online Retail II dataset.
* ``source="synthetic"`` -> generate a realistic look-alike (no network needed).
* ``source="auto"``    -> use the cached/real data if available or reachable,
                          otherwise fall back to synthetic.

The synthetic generator matters: it lets the whole pipeline, the tests and CI
run deterministically offline, and it deliberately injects the same messiness
(cancellations, missing customer ids, bad prices) that the cleaning step is
designed to remove.
"""

from __future__ import annotations

import io
import zipfile
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

from . import config


# ---------------------------------------------------------------------------
# Real data
# ---------------------------------------------------------------------------
def download_raw(force: bool = False) -> pd.DataFrame:
    """Download the UCI Online Retail II dataset and cache it as CSV.

    The archive ships as a single .xlsx with two sheets (one per year); we
    concatenate them and persist a combined CSV so subsequent loads are fast.
    """
    config.ensure_dirs()
    if config.RAW_CACHE.exists() and not force:
        return pd.read_csv(config.RAW_CACHE, parse_dates=["invoice_date"])

    req = Request(config.DATASET_URL, headers={"User-Agent": "Mozilla/5.0"})
    with urlopen(req, timeout=60) as resp:  # noqa: S310 (trusted UCI URL)
        blob = resp.read()

    with zipfile.ZipFile(io.BytesIO(blob)) as zf:
        xlsx_name = next(n for n in zf.namelist() if n.lower().endswith(".xlsx"))
        with zf.open(xlsx_name) as fh:
            sheets = pd.read_excel(fh, sheet_name=None, engine="openpyxl")

    raw = pd.concat(sheets.values(), ignore_index=True)
    raw = _standardise_columns(raw)
    raw.to_csv(config.RAW_CACHE, index=False)
    return raw


def _standardise_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Map the dataset's original headers to our snake_case schema."""
    rename = {
        "Invoice": "invoice",
        "StockCode": "stock_code",
        "Description": "description",
        "Quantity": "quantity",
        "InvoiceDate": "invoice_date",
        "Price": "price",
        "Customer ID": "customer_id",
        "Country": "country",
    }
    df = df.rename(columns=rename)
    df["invoice"] = df["invoice"].astype(str)
    df["stock_code"] = df["stock_code"].astype(str)
    df["invoice_date"] = pd.to_datetime(df["invoice_date"])
    return df[config.COLUMNS]


# ---------------------------------------------------------------------------
# Synthetic data
# ---------------------------------------------------------------------------
_PRODUCTS = [
    ("85123A", "WHITE HANGING HEART T-LIGHT HOLDER", 2.95),
    ("71053", "WHITE METAL LANTERN", 3.39),
    ("84406B", "CREAM CUPID HEARTS COAT HANGER", 2.75),
    ("22423", "REGENCY CAKESTAND 3 TIER", 12.75),
    ("47566", "PARTY BUNTING", 4.95),
    ("21730", "GLASS STAR FROSTED T-LIGHT HOLDER", 4.25),
    ("22720", "SET OF 3 CAKE TINS PANTRY DESIGN", 4.95),
    ("20725", "LUNCH BAG RED RETROSPOT", 1.65),
    ("23203", "JUMBO BAG VINTAGE DOILY", 2.08),
    ("22960", "JAM MAKING SET WITH JARS", 4.25),
    ("22961", "JAM MAKING SET PRINTED", 1.45),
    ("84879", "ASSORTED COLOUR BIRD ORNAMENT", 1.69),
    ("22086", "PAPER CHAIN KIT 50'S CHRISTMAS", 2.95),
    ("21212", "PACK OF 72 RETROSPOT CAKE CASES", 0.55),
]

_COUNTRIES = [
    ("United Kingdom", 0.90),
    ("Germany", 0.03),
    ("France", 0.03),
    ("EIRE", 0.02),
    ("Spain", 0.01),
    ("Netherlands", 0.01),
]


def generate_synthetic(
    n_customers: int = 4000,
    seed: int = config.RANDOM_SEED,
    start: str = "2009-12-01",
    end: str = "2011-12-09",
) -> pd.DataFrame:
    """Generate a realistic online-retail transaction log.

    Design choices that mirror the real dataset and give the pipeline something
    meaningful to learn:

    * Heterogeneous customers: each has a latent purchase rate and lifespan, so
      recency/frequency/monetary vary and retention is genuinely predictable.
    * Seasonality: a pre-Christmas lift in the fourth quarter.
    * Messiness: ~1.5% cancellations (negative quantity, invoice prefixed 'C'),
      a slice of guest orders with missing ``customer_id``, and a few bad rows
      with non-positive price -- all targets for the cleaning step.
    """
    rng = np.random.default_rng(seed)
    start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)
    span_days = (end_ts - start_ts).days

    prod_codes = np.arange(len(_PRODUCTS))
    prod_pop = rng.dirichlet(np.ones(len(_PRODUCTS)) * 0.6)  # a few popular SKUs
    countries, country_p = zip(*_COUNTRIES)

    rows: list[dict] = []
    invoice_no = 500000

    # Per-customer latent traits.
    purchase_rate = rng.gamma(shape=1.4, scale=1.0, size=n_customers)  # orders/quarter-ish
    lifespan_frac = rng.beta(1.6, 1.8, size=n_customers)               # fraction of window active
    first_offset = rng.uniform(0, 0.6, size=n_customers) * span_days

    for cust in range(n_customers):
        cid = 12000 + cust
        home = rng.choice(len(countries), p=np.array(country_p) / sum(country_p))
        n_orders = 1 + rng.poisson(purchase_rate[cust] * 6)
        active_days = max(15, lifespan_frac[cust] * span_days)
        c_start = first_offset[cust]

        for _ in range(n_orders):
            day = c_start + rng.uniform(0, active_days)
            if day > span_days:
                continue
            order_date = start_ts + pd.Timedelta(days=float(day))
            # Q4 seasonal lift.
            if order_date.month in (10, 11, 12) and rng.random() < 0.35:
                order_date = order_date  # kept; weighting handled by extra basket size
            invoice_no += 1
            basket = 1 + rng.poisson(2.5)
            seasonal = 1.5 if order_date.month in (11, 12) else 1.0
            for _ in range(basket):
                p = rng.choice(prod_codes, p=prod_pop)
                code, desc, base_price = _PRODUCTS[p]
                qty = int(max(1, rng.poisson(4 * seasonal)))
                price = round(base_price * rng.uniform(0.9, 1.15), 2)
                rows.append(
                    {
                        "invoice": str(invoice_no),
                        "stock_code": code,
                        "description": desc,
                        "quantity": qty,
                        "invoice_date": order_date,
                        "price": price,
                        "customer_id": float(cid),
                        "country": countries[home],
                    }
                )

    df = pd.DataFrame(rows)

    # --- inject messiness -------------------------------------------------
    n = len(df)
    # cancellations: negative quantity, 'C'-prefixed invoice
    cancel_idx = rng.choice(n, size=int(0.015 * n), replace=False)
    df.loc[cancel_idx, "quantity"] = -df.loc[cancel_idx, "quantity"].abs()
    df.loc[cancel_idx, "invoice"] = "C" + df.loc[cancel_idx, "invoice"].astype(str)
    # guest checkouts: missing customer id
    guest_idx = rng.choice(n, size=int(0.05 * n), replace=False)
    df.loc[guest_idx, "customer_id"] = np.nan
    # bad prices
    bad_idx = rng.choice(n, size=int(0.004 * n), replace=False)
    df.loc[bad_idx, "price"] = 0.0

    df = df.sort_values("invoice_date").reset_index(drop=True)
    return df[config.COLUMNS]


# ---------------------------------------------------------------------------
# Unified loader
# ---------------------------------------------------------------------------
def load_transactions(source: str = "auto", **kwargs) -> pd.DataFrame:
    """Return a raw transactions DataFrame from the requested source.

    Parameters
    ----------
    source : {"auto", "real", "synthetic"}
        ``auto`` prefers the real dataset (cached or freshly downloaded) and
        falls back to synthetic if the network is unavailable.
    """
    if source == "synthetic":
        return generate_synthetic(**kwargs)
    if source == "real":
        return download_raw()
    if source == "auto":
        try:
            return download_raw()
        except Exception as exc:  # noqa: BLE001 - offline fallback is intentional
            print(f"[data] real dataset unavailable ({exc}); using synthetic data.")
            return generate_synthetic(**kwargs)
    raise ValueError(f"unknown source: {source!r}")
