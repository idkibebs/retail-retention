"""Run the full pipeline end to end: data -> EDA -> features -> model -> report.

Usage:
    python scripts/run_all.py --source auto
"""

from __future__ import annotations

import argparse
import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _run(script: str, argv: list[str]) -> None:
    print(f"\n{'=' * 70}\n>>> {script} {' '.join(argv)}\n{'=' * 70}")
    sys.argv = [script, *argv]
    runpy.run_path(str(HERE / script), run_name="__main__")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", choices=["auto", "real", "synthetic"], default="auto")
    args = ap.parse_args()

    sys.path.insert(0, str(HERE))  # let steps import the shared _io helper
    _run("00_get_data.py", ["--source", args.source])
    _run("01_eda.py", [])
    _run("02_features.py", [])
    _run("03_model.py", [])
    _run("04_report.py", [])
    print("\nDone. See reports/REPORT.md")


if __name__ == "__main__":
    main()
