"""Retail retention analytics toolkit.

A small, tested library for turning raw online-retail transactions into
retention insight: cleaning, RFM segmentation, cohort analysis and a
leak-free repeat-purchase (churn) model.
"""

from __future__ import annotations

__version__ = "0.1.0"

from . import config, data, clean, features, model, plots

__all__ = ["config", "data", "clean", "features", "model", "plots", "__version__"]
