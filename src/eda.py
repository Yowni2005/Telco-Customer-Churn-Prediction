"""Task 1 - Exploratory Data Analysis: statistics and figures for the report."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from scipy.stats import chi2_contingency, mannwhitneyu

from config import FIG_DIR, RES_DIR, TARGET
from data_prep import charge_increase, clean, engineer, load_raw

sns.set_theme(style="whitegrid", palette="Set2",
              rc={"axes.axisbelow": True, "axes.grid.axis": "y"})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG_DIR / name, dpi=150)
    plt.close(fig)


def main():
    raw = load_raw()
    stats = {
        "rows": int(raw.shape[0]), "cols": int(raw.shape[1]),
        "duplicate_ids": int(raw["customerID"].duplicated().sum()),
        "blank_totalcharges": int((raw["TotalCharges"].str.strip() == "").sum()),
        "churn_counts": raw[TARGET].value_counts().to_dict(),
    }
    df = clean(raw)
    stats["churn_rate"] = round(df[TARGET].mean(), 4)
    num = ["tenure", "MonthlyCharges", "TotalCharges"]
    stats["numeric_summary"] = df[num].describe().round(2).to_dict()
    stats["skew"] = df[num].skew().round(3).to_dict()

    # 1. Class distribution
    fig, ax = plt.subplots(figsize=(4.5, 3.5))
    counts = df[TARGET].map({0: "No", 1: "Yes"}).value_counts()
    ax.bar(counts.index, counts.values, color=["#66c2a5", "#fc8d62"])
    ax.set_ylim(0, counts.max() * 1.15)
    for i, v in enumerate(counts.values):
        ax.text(i, v + 60, f"{v} ({v / len(df):.1%})", ha="center")
    ax.set(title="Target class distribution", xlabel="Churn", ylabel="Customers")
    save(fig, "01_class_distribution.png")

    # 2. Numeric distributions by churn
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for ax, c in zip(axes, num):
        sns.kdeplot(data=df, x=c, hue=TARGET, common_norm=False, fill=True, ax=ax)
        ax.set_title(f"{c} by churn")
    save(fig, "02_numeric_kde.png")

    # Statistical tests: numeric (Mann-Whitney U), categorical (chi-square)
    tests = {}
    for c in num:
        p = mannwhitneyu(df.loc[df[TARGET] == 1, c], df.loc[df[TARGET] == 0, c]).pvalue
        tests[c] = {"test": "Mann-Whitney U", "p": float(p),
                    "median_churn": float(df.loc[df[TARGET] == 1, c].median()),
                    "median_stay": float(df.loc[df[TARGET] == 0, c].median())}
    cats = [c for c in df.columns if df[c].dtype != "int64" and df[c].dtype != "float64"
            and c not in ("customerID",)]
    rates = {}
    for c in cats:
        ct = pd.crosstab(df[c], df[TARGET])
        chi2, p, _, _ = chi2_contingency(ct, correction=False)  # plain Pearson chi2 for Cramer's V
        n = ct.values.sum()
        cramers_v = (chi2 / (n * (min(ct.shape) - 1))) ** 0.5
        tests[c] = {"test": "chi-square", "p": float(p), "cramers_v": round(cramers_v, 3)}
        rates[c] = df.groupby(c)[TARGET].mean().round(3).to_dict()
    stats["tests"] = tests
    stats["churn_rate_by_category"] = rates

    # 3. Churn rate by key categorical attributes
    key = ["Contract", "InternetService", "PaymentMethod", "TechSupport",
           "OnlineSecurity", "PaperlessBilling", "SeniorCitizen", "gender"]
    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    for ax, c in zip(axes.ravel(), key):
        r = df.groupby(c)[TARGET].mean().sort_values(ascending=False)
        ax.bar([s.replace(" (automatic)", "\n(auto)").replace(" ", "\n", 1) for s in r.index],
               r.values, color=sns.color_palette("Set2", len(r)))
        ax.axhline(df[TARGET].mean(), ls="--", c="grey", lw=1)
        ax.set(title=f"{c} (Cramér's V={tests[c]['cramers_v']})", ylim=(0, 0.5), ylabel="Churn rate")
        ax.tick_params(axis="x", labelsize=8)
    save(fig, "03_churn_rate_categorical.png")

    # 4. Tenure buckets x contract
    df["TenureBand"] = pd.cut(df["tenure"], [-1, 12, 24, 48, 72],
                              labels=["0-12", "13-24", "25-48", "49-72"])
    pv = df.pivot_table(index="TenureBand", columns="Contract", values=TARGET,
                        aggfunc="mean", observed=True)
    stats["tenure_contract_churn"] = pv.round(3).to_dict()
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.heatmap(pv, annot=True, fmt=".0%", cmap="Reds", ax=ax)
    ax.set_title("Churn rate: tenure band x contract")
    save(fig, "04_tenure_contract_heatmap.png")

    # 5. Correlation of numeric + engineered features
    eng = engineer(df.drop(columns=["TenureBand"]))
    eng["TotalCharges"] = df["TotalCharges"]
    eng["ChargeIncrease"] = charge_increase(df)
    cols = ["tenure", "MonthlyCharges", "TotalCharges", "NumServices",
            "NoProtectionAddons", "AutoPay", "ChargeIncrease", TARGET]
    corr = eng[cols].corr()
    stats["correlations"] = corr.round(3).to_dict()
    fig, ax = plt.subplots(figsize=(7.5, 6))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Pearson correlation (numeric & engineered features)")
    save(fig, "05_correlation.png")

    # 6. Outlier check (IQR rule)
    out = {}
    for c in num:
        q1, q3 = df[c].quantile([.25, .75])
        iqr = q3 - q1
        out[c] = int(((df[c] < q1 - 1.5 * iqr) | (df[c] > q3 + 1.5 * iqr)).sum())
    stats["iqr_outliers"] = out

    with open(RES_DIR / "eda_stats.json", "w") as f:
        json.dump(stats, f, indent=2, default=str)
    print(json.dumps({k: stats[k] for k in ["rows", "churn_rate", "blank_totalcharges",
                                            "duplicate_ids", "skew", "iqr_outliers"]}, indent=1))


if __name__ == "__main__":
    main()
