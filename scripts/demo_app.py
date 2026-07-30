"""Headless live-demo of the Streamlit app via Streamlit's AppTest harness.

Runs the real app end to end (data load, model, analytics, scorer) with no
browser, then drives the interactive scorer to show it responding.
"""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"


def run(recency, frequency, tenure, monetary):
    at = AppTest.from_file(str(APP), default_timeout=300).run()
    assert not at.exception, at.exception
    # sliders in declared order: recency, frequency, tenure, monetary
    at.slider[0].set_value(recency)
    at.slider[1].set_value(frequency)
    at.slider[2].set_value(tenure)
    at.slider[3].set_value(monetary).run()
    return at


def main() -> None:
    at = run(20, 8, 400, 1800)

    print("App executed with no exceptions.\n")
    print("KPIs rendered:")
    for m in at.metric[:4]:
        print(f"   {m.label:16s} {m.value}")

    print("\nLive scorer responding to different customer profiles:")
    print("-" * 60)
    scenarios = [
        ("Loyal (recency 7d, 25 orders, £6000)", dict(recency=7, frequency=25, tenure=600, monetary=6000)),
        ("Average (recency 60d, 6 orders, £900)", dict(recency=60, frequency=6, tenure=400, monetary=900)),
        ("At risk (recency 300d, 2 orders, £120)", dict(recency=300, frequency=2, tenure=350, monetary=120)),
    ]
    for name, kw in scenarios:
        at = run(**kw)
        p = at.metric[4].value        # P(buys again)
        value = at.metric[5].value    # predicted next-window value
        print(f"   {name:42s} -> P(repeat)={p:>4}   value={value}")

    print("\nTables rendered:", len(at.dataframe), "| metrics:", len(at.metric))


if __name__ == "__main__":
    main()
