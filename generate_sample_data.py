"""
Generate SAMPLE control and test files in the same format as the Kaggle
"Marketing A/B Testing" dataset (semicolon separated, dates like 1.08.2019).

They are written to data/sample/ so they never overwrite your real data.
Run the project on them with:  python src/ab_test_analysis.py --sample

Usage:
    python src/generate_sample_data.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(7)
out = Path(__file__).resolve().parent.parent / "data" / "sample"
out.mkdir(parents=True, exist_ok=True)

HEADER = [
    "Campaign Name", "Date", "Spend [USD]", "# of Impressions", "Reach",
    "# of Website Clicks", "# of Searches", "# of View Content", "# of Add to Cart", "# of Purchase",
]


def make(name, spend_mean, click_rate, purchase_rate):
    rows = []
    for day in range(1, 31):
        impressions = int(rng.integers(70_000, 145_000))
        reach = int(impressions * rng.uniform(0.7, 0.95))
        clicks = int(impressions * rng.normal(click_rate, 0.012))
        searches = int(clicks * rng.uniform(0.3, 0.6))
        view = int(searches * rng.uniform(0.8, 0.95))
        cart = int(clicks * rng.uniform(0.15, 0.4))
        purchases = int(clicks * rng.normal(purchase_rate, 0.04))
        spend = int(rng.normal(spend_mean, 350))
        rows.append([name, f"{day}.08.2019", spend, impressions, reach, clicks, searches, view, cart, purchases])
    df = pd.DataFrame(rows, columns=HEADER)
    # The real files each contain one day with missing values.
    df.loc[4, HEADER[2:]] = np.nan
    return df


for name, fname, spend, ctr, conv in [
    ("Control Campaign", "control_group.csv", 2300, 0.045, 0.10),
    ("Test Campaign", "test_group.csv", 2550, 0.050, 0.115),
]:
    df = make(name, spend, ctr, conv)
    df.to_csv(out / fname, sep=";", index=False)
    print(f"Wrote {out / fname}")
