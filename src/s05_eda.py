"""Activity 5 - Exploratory business analytics with statistical tests.

Outputs segment KPI tables, significance tests and charts.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from scipy import stats

from config import CHARTS, PROCESSED, SEGMENTS, TABLES, ensure_dirs

plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "font.size": 9})
BLUE, RED, GREY = "#2f6db5", "#c4453a", "#9aa3ad"


def segment_kpis(df, seg):
    k = df.groupby(seg).agg(
        feedback=("Feedback_ID", "count"),
        negative_rate=("Is_Negative", "mean"),
        avg_rating=("Rating", "mean"),
        avg_csat=("CSAT_Score", "mean"),
        low_csat_rate=("Low_CSAT_Flag", "mean"),
        avg_resolution_h=("Resolution_Time_Hours", "mean"),
        repeat_rate=("Repeat_Purchase_Flag", "mean"),
        avg_revenue=("Customer_Revenue_INR", "mean"),
    )
    k["revenue_at_risk_inr"] = df[df.Is_Negative == 1].groupby(seg)["Customer_Revenue_INR"].sum()
    return k.round(4).sort_values("negative_rate", ascending=False)


def main():
    ensure_dirs()
    df = pd.read_csv(PROCESSED / "customer_voice_clean.csv")
    tests = []

    # Overall KPIs (Metric Guidance definitions)
    overall = {
        "Total feedback": len(df),
        "Unique customers": df.Customer_ID.nunique(),
        "Negative Sentiment Rate": df.Is_Negative.mean(),
        "Positive Sentiment Rate": (df.Reference_Sentiment == "Positive").mean(),
        "Average Rating": df.Rating.mean(),
        "Average CSAT": df.CSAT_Score.mean(),
        "Low CSAT rate (<=2.5)": df.Low_CSAT_Flag.mean(),
        "Repeat Purchase Rate": df.Repeat_Purchase_Flag.mean(),
        "Average Resolution Time (h)": df.Resolution_Time_Hours.mean(),
        "Total revenue (INR)": df.Customer_Revenue_INR.sum(),
        "Revenue at Risk - negative feedback (INR)": df.loc[df.Is_Negative == 1, "Customer_Revenue_INR"].sum(),
    }
    overall = pd.Series(overall).round(4)
    overall.to_csv(TABLES / "kpi_overall.csv", header=["value"])
    print("OVERALL KPIs\n", overall.to_string())

    # Segment KPIs + chi-square (sentiment independence) + Kruskal-Wallis (CSAT differences)
    for seg in SEGMENTS:
        k = segment_kpis(df, seg)
        k.to_csv(TABLES / f"kpi_by_{seg.lower()}.csv")
        ct = pd.crosstab(df[seg], df.Reference_Sentiment)
        chi2, p, dof, _ = stats.chi2_contingency(ct)
        cramers_v = (chi2 / (len(df) * (min(ct.shape) - 1))) ** 0.5
        tests.append({"test": "Chi-square: sentiment vs " + seg, "statistic": chi2, "dof": dof, "p_value": p,
                      "effect_size": cramers_v, "effect_measure": "Cramer's V"})
        groups = [g.CSAT_Score.values for _, g in df.groupby(seg)]
        h, p2 = stats.kruskal(*groups)
        tests.append({"test": "Kruskal-Wallis: CSAT by " + seg, "statistic": h, "dof": len(groups) - 1, "p_value": p2,
                      "effect_size": (h - len(groups) + 1) / (len(df) - len(groups)), "effect_measure": "epsilon^2"})
        print(f"\nKPIs by {seg}\n", k.to_string())

    # Relationships between numeric KPIs
    num = ["Rating", "CSAT_Score", "Resolution_Time_Hours", "Customer_Revenue_INR", "Order_Count", "Repeat_Purchase_Flag"]
    corr = df[num].corr(method="spearman").round(3)
    corr.to_csv(TABLES / "spearman_correlations.csv")
    print("\nSpearman correlations\n", corr.to_string())
    for a, b in [("Resolution_Time_Hours", "CSAT_Score"), ("Rating", "CSAT_Score"), ("Rating", "Repeat_Purchase_Flag"),
                 ("Resolution_Time_Hours", "Rating"), ("CSAT_Score", "Repeat_Purchase_Flag")]:
        r, p = stats.spearmanr(df[a], df[b])
        tests.append({"test": f"Spearman: {a} vs {b}", "statistic": r, "dof": None, "p_value": p,
                      "effect_size": r, "effect_measure": "rho"})

    # Repeat rate: negative vs non-negative (two-proportion chi-square)
    ct = pd.crosstab(df.Is_Negative, df.Repeat_Purchase_Flag)
    chi2, p, _, _ = stats.chi2_contingency(ct)
    rr = df.groupby("Is_Negative").Repeat_Purchase_Flag.mean()
    tests.append({"test": "Chi-square: repeat purchase vs negative sentiment", "statistic": chi2, "dof": 1, "p_value": p,
                  "effect_size": rr[1] - rr[0], "effect_measure": "diff in repeat rate (neg - non-neg)"})

    t = pd.DataFrame(tests)
    t["significant_5pct"] = t.p_value < 0.05
    t.round(5).to_csv(TABLES / "statistical_tests.csv", index=False)
    print("\nSTATISTICAL TESTS\n", t.round(4).to_string(index=False))

    # By sentiment: outcome profile
    prof = df.groupby("Reference_Sentiment")[["CSAT_Score", "Resolution_Time_Hours", "Repeat_Purchase_Flag",
                                              "Customer_Revenue_INR", "Order_Count"]].mean().round(3)
    prof.to_csv(TABLES / "outcomes_by_sentiment.csv")
    print("\nOutcomes by sentiment\n", prof.to_string())

    # ---------------- Charts ----------------
    k = segment_kpis(df, "Issue_Category").sort_values("negative_rate")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(k.index, k.negative_rate * 100, color=[RED if v >= k.negative_rate.quantile(0.75) else BLUE for v in k.negative_rate])
    ax.axvline(df.Is_Negative.mean() * 100, color=GREY, ls="--", lw=1, label=f"Overall {df.Is_Negative.mean():.1%}")
    ax.set(xlabel="Negative sentiment rate (%)", title="Negative sentiment rate by issue category")
    ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(CHARTS / "01_negative_rate_by_issue.png"); plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    for ax, seg in zip(axes, ["Channel", "Region", "Feedback_Source"]):
        k = segment_kpis(df, seg).sort_values("negative_rate")
        ax.barh(k.index, k.negative_rate * 100, color=BLUE)
        ax.axvline(df.Is_Negative.mean() * 100, color=GREY, ls="--", lw=1)
        ax.set(title=seg.replace("_", " "), xlabel="Negative rate (%)")
    fig.suptitle("Negative sentiment rate by segment (dashed = overall)", fontweight="bold")
    fig.tight_layout(); fig.savefig(CHARTS / "02_negative_rate_by_segment.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 3.6))
    order = ["Negative", "Neutral", "Positive"]
    ax.boxplot([df.loc[df.Reference_Sentiment == s, "CSAT_Score"] for s in order], tick_labels=order)
    ax.set(ylabel="CSAT score", title="CSAT distribution by sentiment")
    fig.tight_layout(); fig.savefig(CHARTS / "03_csat_by_sentiment.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 3.6))
    b = df.groupby("Resolution_Band", observed=True).agg(csat=("CSAT_Score", "mean"), neg=("Is_Negative", "mean"))
    b = b.reindex(["<=6h", "6-12h", "12-24h", ">24h"])
    ax.bar(b.index, b.csat, color=BLUE)
    ax2 = ax.twinx(); ax2.plot(b.index, b.neg * 100, color=RED, marker="o")
    ax.set(ylabel="Avg CSAT", xlabel="Resolution time band", title="Resolution time vs CSAT and negative rate")
    ax2.set_ylabel("Negative rate (%)", color=RED)
    fig.tight_layout(); fig.savefig(CHARTS / "04_resolution_vs_csat.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 3.6))
    r = df.groupby("Reference_Sentiment").Repeat_Purchase_Flag.mean().reindex(order) * 100
    ax.bar(r.index, r.values, color=[RED, GREY, BLUE])
    for i, v in enumerate(r.values):
        ax.text(i, v + 1, f"{v:.1f}%", ha="center")
    ax.set(ylabel="Repeat purchase rate (%)", title="Repeat purchase rate by sentiment", ylim=(0, 100))
    fig.tight_layout(); fig.savefig(CHARTS / "05_repeat_by_sentiment.png"); plt.close(fig)

    piv = df.pivot_table(index="Channel", columns="Issue_Category", values="Is_Negative", aggfunc="mean") * 100
    fig, ax = plt.subplots(figsize=(9, 3.4))
    im = ax.imshow(piv.values, cmap="Reds", aspect="auto")
    ax.set_xticks(range(len(piv.columns)), piv.columns, rotation=30, ha="right")
    ax.set_yticks(range(len(piv.index)), piv.index)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            ax.text(j, i, f"{piv.values[i, j]:.0f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, label="Negative rate (%)")
    ax.set_title("Negative rate (%): channel x issue hotspots")
    fig.tight_layout(); fig.savefig(CHARTS / "06_channel_issue_heatmap.png"); plt.close(fig)


if __name__ == "__main__":
    main()
