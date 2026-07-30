"""Central configuration: paths, dataset location and modelling parameters.

Everything that another script might want to tweak lives here so the rest of
the codebase stays free of magic numbers and hard-coded paths.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths (all resolved relative to the repository root, so the code runs the
# same whether it is launched from the root, a notebook, or CI).
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# Cached copy of the combined raw transactions (real dataset).
RAW_CACHE = RAW_DIR / "online_retail_II.csv"

# ---------------------------------------------------------------------------
# Dataset source (UCI Online Retail II, ~1M transactions, 2009-2011).
# https://archive.ics.uci.edu/dataset/502/online+retail+ii
# ---------------------------------------------------------------------------
DATASET_URL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"

# Canonical, snake_case column names used everywhere downstream.
COLUMNS = [
    "invoice",
    "stock_code",
    "description",
    "quantity",
    "invoice_date",
    "price",
    "customer_id",
    "country",
]

RANDOM_SEED = 42


@dataclass(frozen=True)
class ModelParams:
    """Parameters for the repeat-purchase (churn) prediction task.

    The task: using everything a customer did up to ``cutoff``, predict whether
    they place another order within ``horizon_days`` after the cutoff. The
    cutoff is chosen automatically as ``max_date - horizon_days`` so that the
    label window always has real data to look at (no leakage, no empty labels).
    """

    horizon_days: int = 90          # length of the future window we predict into
    min_observation_days: int = 30  # a customer must be observable this long pre-cutoff
    test_size: float = 0.25
    random_seed: int = RANDOM_SEED


PARAMS = ModelParams()


def ensure_dirs() -> None:
    """Create the output directories if they do not already exist."""
    for d in (RAW_DIR, PROCESSED_DIR, REPORTS_DIR, FIGURES_DIR):
        d.mkdir(parents=True, exist_ok=True)
