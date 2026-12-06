"""
A/B Test Analysis: Control campaign vs Test campaign (Marketing A/B Testing dataset)

Two files are needed (same columns, ';' separated):
    data/control_group.csv   Control Campaign, 30 days
    data/test_group.csv      Test Campaign, 30 days
Columns: Campaign Name; Date; Spend [USD]; # of Impressions; Reach; # of Website Clicks;
         # of Searches; # of View Content; # of Add to Cart; # of Purchase

Each row is one DAY, so each group has about 30 observations. We compare the daily
metrics of the two campaigns and test whether the differences are real or just luck.

Outputs (outputs/ folder):
    purchase_rate_by_group.png   mean daily purchase rate with 95% CI and every day plotted
    daily_purchases.png          purchases per day, control vs test
    funnel_rates.png             click / cart / purchase rates by group
    ab_test_report.xlsx          Summary, Metric Tests, Daily Data, Cleaning Log
    recommendation.txt           plain-English recommendation

Usage:
    python src/ab_test_analysis.py                  (uses data/control_group.csv + data/test_group.csv)
    python src/ab_test_analysis.py --sample         (uses the generated sample files)
    python src/ab_test_analysis.py --control path/a.csv --test path/b.csv
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.power import TTestIndPower

ROOT = Path(__file__).resolve().parent.parent

COLUMNS = {
    "Campaign Name": "campaign",
    "Date": "date",
    "Spend [USD]": "spend",
    "# of Impressions": "impressions",
    "Reach": "reach",
    "# of Website Clicks": "clicks",
    "# of Searches": "searches",
    "# of View Content": "view_content",
    "# of Add to Cart": "add_to_cart",
    "# of Purchase": "purchases",
}

# metric key: (label, higher_is_better, is_percentage)
METRICS = {
    "purchase_rate": ("Purchases per website click", True, True),
    "ctr": ("Click-through rate (clicks / impressions)", True, True),
    "cart_rate": ("Add-to-cart per website click", True, True),
    "purchases": ("Purchases per day", True, False),
    "cost_per_purchase": ("Cost per purchase (USD)", False, False),
}
PRIMARY = "purchase_rate"


def parse_args():
    p = argparse.ArgumentParser(description="A/B test analysis: control vs test campaign")
    p.add_argument("--control", default=str(ROOT / "data" / "control_group.csv"))
    p.add_argument("--test", default=str(ROOT / "data" / "test_group.csv"))
    p.add_argument("--sample", action="store_true", help="use the generated sample files in data/sample/")
    p.add_argument("--out", default=str(ROOT / "outputs"))
    p.add_argument("--alpha", type=float, default=0.05, help="significance level")
    return p.parse_args()


# ------------------------------------------------------------------ 1. Load and clean
def load_group(path, label, log):
    path = Path(path)
    if not path.exists():
        raise SystemExit(
            f"\nFile not found: {path}\n"
            "Put the Kaggle files in the data/ folder as control_group.csv and test_group.csv,\n"
            "or run with --sample to try the project on generated sample data.\n"
        )
    header = path.read_text(encoding="utf-8-sig").splitlines()[0]
    sep = ";" if header.count(";") >= header.count(",") else ","
    df = pd.read_csv(path, sep=sep, encoding="utf-8-sig")
    df.columns = [c.strip() for c in df.columns]
    missing_cols = [c for c in COLUMNS if c not in df.columns]
    if missing_cols:
        raise SystemExit(f"\n{path.name} is missing columns: {missing_cols}\nFound: {list(df.columns)}\n")
    df = df.rename(columns=COLUMNS)[list(COLUMNS.values())]
    log.append((f"{label}: rows loaded", len(df)))

    df = df.dropna(how="all")
    n_missing = int(df.isna().any(axis=1).sum())
    df = df.dropna()
    log.append((f"{label}: rows with missing values removed", n_missing))

    df["date"] = pd.to_datetime(df["date"], format="%d.%m.%Y", dayfirst=True)
    n_dupes = int(df["date"].duplicated().sum())
    df = df.drop_duplicates(subset="date", keep="first")
    log.append((f"{label}: duplicate dates removed", n_dupes))

    for c in df.columns.difference(["campaign", "date"]):
        df[c] = pd.to_numeric(df[c])
    df["group"] = label
    log.append((f"{label}: rows after cleaning", len(df)))
    return df.sort_values("date").reset_index(drop=True)


def add_metrics(df):
    df = df.copy()
    df["purchase_rate"] = df["purchases"] / df["clicks"]
    df["ctr"] = df["clicks"] / df["impressions"]
    df["cart_rate"] = df["add_to_cart"] / df["clicks"]
    df["cost_per_purchase"] = df["spend"] / df["purchases"]
    return df


# ------------------------------------------------------------------ 2. Statistics
def compare(a, b, alpha):
    """a = control values, b = test values. Welch t-test + Mann-Whitney U + effect size."""
    na, nb = len(a), len(b)
    ma, mb = a.mean(), b.mean()
    va, vb = a.var(ddof=1), b.var(ddof=1)
    diff = mb - ma
    se = np.sqrt(va / na + vb / nb)
    df_w = se**4 / ((va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1))
    t_crit = stats.t.ppf(1 - alpha / 2, df_w)
    t_stat, p_t = stats.ttest_ind(b, a, equal_var=False)
    _, p_mw = stats.mannwhitneyu(b, a, alternative="two-sided")
    pooled_sd = np.sqrt(((na - 1) * va + (nb - 1) * vb) / (na + nb - 2))
    return dict(
        control_mean=ma, test_mean=mb, diff=diff, rel_diff=diff / ma,
        ci_low=diff - t_crit * se, ci_high=diff + t_crit * se,
        t=t_stat, p_ttest=p_t, p_mannwhitney=p_mw,
        cohens_d=diff / pooled_sd, pooled_sd=pooled_sd,
    )


def run_tests(df, alpha):
    ctrl = df[df["group"] == "Control"]
    test = df[df["group"] == "Test"]
    results = {k: compare(ctrl[k], test[k], alpha) for k in METRICS}

    n = min(len(ctrl), len(test))
    mde_d = TTestIndPower().solve_power(effect_size=None, nobs1=n, alpha=alpha, power=0.8, ratio=1.0)
    power = {
        "n_per_group": n,
        "mde_d": mde_d,
        "mde_purchase_rate": mde_d * results[PRIMARY]["pooled_sd"],
    }
    return results, power


def recommend(results, power, alpha):
    r = results[PRIMARY]
    c = results["cost_per_purchase"]
    ci = f"95% CI for the difference: {r['ci_low'] * 100:+.2f} to {r['ci_high'] * 100:+.2f} percentage points"
    if r["p_ttest"] < alpha and r["diff"] > 0:
        text = (
            "The TEST campaign converts better. Its purchase rate per website click is "
            f"{r['diff'] * 100:+.2f} percentage points higher (p = {r['p_ttest']:.4f}). {ci}. "
            "Recommendation: roll out the test campaign."
        )
    elif r["p_ttest"] < alpha:
        text = (
            "The TEST campaign converts WORSE. Its purchase rate per website click is "
            f"{r['diff'] * 100:+.2f} percentage points lower (p = {r['p_ttest']:.4f}). {ci}. "
            "Recommendation: keep the control campaign."
        )
    else:
        text = (
            "There is no statistical evidence that the two campaigns differ in purchase rate per website click "
            f"(difference = {r['diff'] * 100:+.2f} percentage points, p = {r['p_ttest']:.4f}). {ci}. "
            f"With {power['n_per_group']} days per group, this test could only detect a large effect "
            f"(about {power['mde_purchase_rate'] * 100:.1f} percentage points at 80% power). "
            "Recommendation: do not switch yet. Run the test longer to detect smaller differences."
        )
    if c["p_ttest"] < alpha:
        better = "cheaper" if c["diff"] < 0 else "more expensive"
        text += (
            f" Separately, the test campaign has a significantly {better} cost per purchase "
            f"({c['diff']:+.2f} USD, p = {c['p_ttest']:.4f})."
        )
    return text


# ------------------------------------------------------------------ 3. Charts
def make_charts(df, results, alpha, out):
    colors = {"Control": "#9aa5b1", "Test": "#2f6fed"}
    rng = np.random.default_rng(0)

    # Chart 1: mean purchase rate with CI and every day shown
    fig, ax = plt.subplots(figsize=(6.5, 4.8))
    for i, g in enumerate(["Control", "Test"]):
        vals = df.loc[df["group"] == g, PRIMARY]
        m = vals.mean()
        lo, hi = stats.t.interval(1 - alpha, len(vals) - 1, loc=m, scale=stats.sem(vals))
        ax.bar(i, m, color=colors[g], width=0.5, alpha=0.85, yerr=[[m - lo], [hi - m]], capsize=8)
        ax.scatter(i + rng.uniform(-0.12, 0.12, len(vals)), vals, color="black", s=12, alpha=0.5, zorder=3)
        ax.text(i, hi + 0.01, f"{m * 100:.1f}%", ha="center", fontweight="bold")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Control campaign", "Test campaign"])
    ax.set_ylabel("Purchases per website click")
    ax.set_title(f"Daily purchase rate by group (mean, {int((1 - alpha) * 100)}% CI, dots = days)")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    fig.tight_layout()
    fig.savefig(out / "purchase_rate_by_group.png", dpi=150)
    plt.close(fig)

    # Chart 2: purchases per day
    fig, ax = plt.subplots(figsize=(8.5, 4))
    for g in ["Control", "Test"]:
        d = df[df["group"] == g]
        ax.plot(d["date"].dt.day, d["purchases"], label=g, color=colors[g], marker="o", ms=3)
    ax.set_xlabel("Day of month")
    ax.set_ylabel("Purchases")
    ax.set_title("Purchases per day: control vs test")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "daily_purchases.png", dpi=150)
    plt.close(fig)

    # Chart 3: funnel rates
    keys = ["ctr", "cart_rate", "purchase_rate"]
    labels = ["Clicks per\nimpression", "Add-to-cart\nper click", "Purchases\nper click"]
    x = np.arange(len(keys))
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for j, g in enumerate(["Control", "Test"]):
        vals = [df.loc[df["group"] == g, k].mean() for k in keys]
        bars = ax.bar(x + (j - 0.5) * 0.36, vals, 0.36, label=g, color=colors[g])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.005, f"{v * 100:.1f}%", ha="center", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_title("Average daily funnel rates")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "funnel_rates.png", dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------ 4. Excel report
def write_excel(df, results, power, log, text, alpha, out):
    summary = (
        df.groupby("group")
        .agg(
            days=("date", "count"),
            spend=("spend", "sum"),
            impressions=("impressions", "sum"),
            clicks=("clicks", "sum"),
            add_to_cart=("add_to_cart", "sum"),
            purchases=("purchases", "sum"),
        )
        .reset_index()
    )
    summary["cost_per_purchase"] = summary["spend"] / summary["purchases"]
    summary["purchases_per_click"] = summary["purchases"] / summary["clicks"]

    rows = []
    for k, (label, higher_better, is_pct) in METRICS.items():
        r = results[k]
        f = 100 if is_pct else 1
        unit = " (percentage points)" if is_pct else ""
        rows.append(
            {
                "Metric": label,
                "Control mean": r["control_mean"] * f,
                "Test mean": r["test_mean"] * f,
                f"Difference{unit}": r["diff"] * f,
                "95% CI low": r["ci_low"] * f,
                "95% CI high": r["ci_high"] * f,
                "p-value (Welch t-test)": r["p_ttest"],
                "p-value (Mann-Whitney)": r["p_mannwhitney"],
                "Cohen's d": r["cohens_d"],
                "Significant?": "Yes" if r["p_ttest"] < alpha else "No",
            }
        )
    tests = pd.DataFrame(rows)
    notes = pd.DataFrame(
        {
            "Item": ["Days per group", "Smallest effect detectable at 80% power (Cohen's d)", "Recommendation"],
            "Value": [power["n_per_group"], round(power["mde_d"], 3), text],
        }
    )
    cleaning = pd.DataFrame(log, columns=["Step", "Rows"])
    daily = df.copy()
    daily["date"] = daily["date"].dt.date

    with pd.ExcelWriter(out / "ab_test_report.xlsx", engine="openpyxl") as xw:
        summary.round(4).to_excel(xw, sheet_name="Summary", index=False)
        tests.round(4).to_excel(xw, sheet_name="Metric Tests", index=False)
        notes.to_excel(xw, sheet_name="Metric Tests", index=False, startrow=len(tests) + 3)
        daily.round(4).to_excel(xw, sheet_name="Daily Data", index=False)
        cleaning.to_excel(xw, sheet_name="Cleaning Log", index=False)
        for ws in xw.book.worksheets:
            for col in ws.columns:
                width = max(len(str(c.value)) if c.value is not None else 0 for c in col)
                ws.column_dimensions[col[0].column_letter].width = min(width + 3, 45)


# ------------------------------------------------------------------ main
def main():
    args = parse_args()
    if args.sample:
        args.control = str(ROOT / "data" / "sample" / "control_group.csv")
        args.test = str(ROOT / "data" / "sample" / "test_group.csv")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    log = []
    df = pd.concat(
        [load_group(args.control, "Control", log), load_group(args.test, "Test", log)],
        ignore_index=True,
    )
    df = add_metrics(df)
    results, power = run_tests(df, args.alpha)
    text = recommend(results, power, args.alpha)

    make_charts(df, results, args.alpha, out)
    write_excel(df, results, power, log, text, args.alpha, out)
    (out / "recommendation.txt").write_text(text + "\n")

    print("=== Data cleaning ===")
    for step, n in log:
        print(f"{step:<48}{n:>5}")
    print("\n=== Metric comparison (Control vs Test) ===")
    print(f"{'Metric':<44}{'Control':>10}{'Test':>10}{'p (t-test)':>12}{'p (MW)':>9}")
    for k, (label, _, is_pct) in METRICS.items():
        r = results[k]
        f = 100 if is_pct else 1
        sfx = "%" if is_pct else ""
        print(
            f"{label:<44}{r['control_mean'] * f:>9.2f}{sfx}{r['test_mean'] * f:>9.2f}{sfx}"
            f"{r['p_ttest']:>12.4f}{r['p_mannwhitney']:>9.4f}"
        )
    print(f"\nDays per group: {power['n_per_group']} | detectable effect at 80% power: d = {power['mde_d']:.2f}")
    print("\n=== Recommendation ===")
    print(text)
    print(f"\nFiles saved in: {out}")


if __name__ == "__main__":
    main()
