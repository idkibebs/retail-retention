"""Step 0 - acquire data, clean it, and cache the result.

Usage:
    python scripts/00_get_data.py --source auto        # real if reachable, else synthetic
    python scripts/00_get_data.py --source synthetic    # offline, deterministic
    python scripts/00_get_data.py --source real         # force UCI download
"""

from __future__ import annotations

import argparse
import json

from retail_retention import clean, config, data


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", choices=["auto", "real", "synthetic"], default="auto")
    args = ap.parse_args()

    config.ensure_dirs()
    print(f"[00] loading transactions (source={args.source}) ...")
    raw = data.load_transactions(source=args.source)
    print(f"[00] raw rows: {len(raw):,}")

    clean_df, report = clean.clean_transactions(raw)
    print(f"[00] clean rows: {len(clean_df):,} ({report.as_dict()['retained_pct']}% retained)")

    out_csv = config.PROCESSED_DIR / "clean_transactions.csv"
    clean_df.to_csv(out_csv, index=False)
    (config.PROCESSED_DIR / "cleaning_report.json").write_text(
        json.dumps(report.as_dict(), indent=2)
    )
    print(f"[00] wrote {out_csv}")


if __name__ == "__main__":
    main()
