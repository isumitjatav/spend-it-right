"""Generate 4 publication-grade, 300-DPI PNG figures for the 6-page PDF report.

Reads real numbers from:
- backend/data/spend_it_right_youniverse.db
- backend/data/appendix_eval_results.json

Outputs into report_assets/:
- fig1_architecture.png
- fig2_budget_allocation.png
- fig3_model_performance.png
- fig4_data_overview.png
"""
import json
import sqlite3
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "backend" / "data" / "spend_it_right_youniverse.db"
EVAL_PATH = ROOT / "backend" / "data" / "appendix_eval_results.json"
OUT_DIR = ROOT / "report_assets"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Cohesive palette
NAVY = "#0f172a"
BLUE = "#2563eb"
BLUE_LIGHT = "#dbeafe"
SLATE = "#64748b"
SLATE_LIGHT = "#f1f5f9"
BORDER = "#cbd5e1"
EMERALD = "#10b981"
EMERALD_LIGHT = "#d1fae5"
AMBER = "#d97706"

mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "axes.edgecolor": BORDER,
    "axes.linewidth": 0.9,
    "text.color": NAVY,
    "axes.labelcolor": NAVY,
    "xtick.color": SLATE,
    "ytick.color": SLATE,
})


def fmt_inr(n: float) -> str:
    """Format integer INR with Indian grouping (e.g., ₹9,76,000)."""
    s = str(int(round(n)))
    if len(s) <= 3:
        return f"₹{s}"
    last3 = s[-3:]
    rest = s[:-3]
    parts = []
    while len(rest) > 2:
        parts.append(rest[-2:])
        rest = rest[:-2]
    if rest:
        parts.append(rest)
    return "₹" + ",".join(reversed(parts)) + "," + last3


def draw_box(ax, x, y, w, h, title, subtitle, fc, ec, title_color=NAVY, sub_color=SLATE, lw=1.4, title_fs=10.5, sub_fs=8.0):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.012,rounding_size=0.02",
        facecolor=fc, edgecolor=ec, linewidth=lw,
    )
    ax.add_patch(box)
    ax.text(x + w / 2, y + h * 0.65, title, ha="center", va="center", fontsize=title_fs, fontweight="bold", color=title_color)
    ax.text(x + w / 2, y + h * 0.30, subtitle, ha="center", va="center", fontsize=sub_fs, color=sub_color, linespacing=1.25)


def draw_arrow(ax, x1, y1, x2, y2, color=SLATE, lw=1.6, style="-|>"):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle=style, mutation_scale=13, linewidth=lw, color=color, shrinkA=2, shrinkB=2,
    )
    ax.add_patch(arr)


def fig1_architecture(n_creators: int, n_posts: int, n_topics: int) -> None:
    fig, ax = plt.subplots(figsize=(11.5, 4.4))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Title
    ax.text(0.5, 0.94, "Spend It Right — Multi-Agent System Architecture", ha="center", va="center",
            fontsize=14, fontweight="bold", color=NAVY)
    ax.text(0.5, 0.875, "Deterministic ML produces all numbers  ·  Grounded LLM handles brief parsing, disagreements & follow-ups",
            ha="center", va="center", fontsize=8.8, color=SLATE)

    # Row of main pipeline boxes
    y_top, h_box = 0.36, 0.38

    # Input: Campaign Brief
    draw_box(
        ax, 0.02, y_top, 0.16, h_box,
        "Campaign Brief",
        "₹10,00,000 budget\nObjective & niche\nTopics to avoid",
        fc=SLATE_LIGHT, ec=NAVY, lw=1.6,
    )

    # Agent 1: Trend Scout
    draw_box(
        ax, 0.22, y_top, 0.165, h_box,
        "1. Trend Scout",
        "Supervised HGBR + Ridge\n4-week growth forecast\nFrozen 200-topic pool",
        fc=BLUE_LIGHT, ec=BLUE, lw=1.6, title_color=NAVY,
    )

    # Agent 2: Influencer Intel
    draw_box(
        ax, 0.42, y_top, 0.175, h_box,
        "2. Influencer Intel",
        "HGBR + Huber ensemble\n66 leak-free dims\nSplit-CQR 80% CI",
        fc=BLUE_LIGHT, ec=BLUE, lw=1.6, title_color=NAVY,
    )

    # Agent 3: Campaign Auditor
    draw_box(
        ax, 0.63, y_top, 0.165, h_box,
        "3. Campaign Auditor",
        "Boxcar LLR spike pulses\np90/p95 cadence gaps\nTF-IDF topic swaps",
        fc=BLUE_LIGHT, ec=BLUE, lw=1.6, title_color=NAVY, title_fs=9.3,
    )

    # Output: Planner + Live UI
    draw_box(
        ax, 0.83, y_top, 0.15, h_box,
        "Allocation Plan",
        "Rate-card solver\nDisagreement log\nFastAPI + React UI",
        fc=EMERALD_LIGHT, ec=EMERALD, lw=1.8, title_color=NAVY,
    )

    # Horizontal arrows between stages
    draw_arrow(ax, 0.18, y_top + h_box / 2, 0.22, y_top + h_box / 2, color=NAVY)
    draw_arrow(ax, 0.385, y_top + h_box / 2, 0.42, y_top + h_box / 2, color=BLUE)
    draw_arrow(ax, 0.595, y_top + h_box / 2, 0.63, y_top + h_box / 2, color=BLUE)
    draw_arrow(ax, 0.795, y_top + h_box / 2, 0.83, y_top + h_box / 2, color=EMERALD)

    # Bracket label above the 3 agents
    ax.plot([0.22, 0.795], [0.79, 0.79], color=BLUE, lw=1.3)
    ax.text(0.5075, 0.818, "Core ML Agent Pipeline (Zero Follower-Count / Price-Band Leakage)",
            ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=BLUE)

    # Bottom Data Layer spanning under the 3 agents
    data_box = FancyBboxPatch(
        (0.11, 0.08), 0.78, 0.16,
        boxstyle="round,pad=0.012,rounding_size=0.02",
        facecolor=NAVY, edgecolor=NAVY, linewidth=1.2,
    )
    ax.add_patch(data_box)
    ax.text(0.5, 0.182, "YouNiverse SQLite Data Layer  (CC-BY-4.0 · EPFL ICWSM'21)",
            ha="center", va="center", fontsize=10.2, fontweight="bold", color="white")
    ax.text(
        0.5, 0.122,
        f"{n_creators:,} creators  ·  {n_posts:,} posts  ·  {n_topics:,} tracked topic-week rows  ·  50 held-out unseen creators (seed 42)",
        ha="center", va="center", fontsize=8.1, color="#cbd5e1",
    )

    # Vertical dashed connectors from Data Layer to 3 agents
    for cx in (0.3025, 0.5075, 0.7125):
        ax.annotate("", xy=(cx, y_top - 0.012), xytext=(cx, 0.255),
                    arrowprops=dict(arrowstyle="-|>", color=SLATE, lw=1.2, ls="--"))

    out = OUT_DIR / "fig1_architecture.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    print(f"Saved {out}")


def fig2_budget_allocation(con: sqlite3.Connection) -> None:
    cur = con.cursor()
    # Pick Plan #2 (₹9,76,000 allocated) if present, else latest plan
    plan_row = cur.execute(
        "SELECT id, total_budget, allocated_budget, status FROM spending_plans WHERE id = 2"
    ).fetchone()
    if not plan_row:
        plan_row = cur.execute(
            "SELECT id, total_budget, allocated_budget, status FROM spending_plans ORDER BY id DESC LIMIT 1"
        ).fetchone()
    plan_id, total_budget, allocated_budget, status = plan_row

    rows = cur.execute("""
        SELECT c.username, c.category, c.price_band, pa.num_posts, pa.amount, pa.expected_median
        FROM plan_allocations pa
        JOIN creators c ON c.id = pa.creator_id
        WHERE pa.plan_id = ?
        ORDER BY pa.amount DESC, pa.expected_median DESC
        LIMIT 10
    """, (plan_id,)).fetchall()

    # Plan #1 vs #2 vs #3 summary
    plan_sums = cur.execute(
        "SELECT id, allocated_budget, total_budget, status FROM spending_plans WHERE id IN (1, 2, 3) ORDER BY id"
    ).fetchall()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6), gridspec_kw={"width_ratios": [1.65, 1.0]})

    # Left: Top 10 creators in Plan #2 by rupee allocation
    labels = [f"@{r[0][:18]} ({r[3]}p)" for r in rows][::-1]
    amounts = [r[4] for r in rows][::-1]
    exp_views = [r[5] for r in rows][::-1]
    y_pos = np.arange(len(labels))

    bars = ax1.barh(y_pos, amounts, color=BLUE, edgecolor="none", height=0.66)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=8.5, color=NAVY)
    ax1.set_xlabel("Allocated Spend (INR)", fontsize=9.5, fontweight="bold")
    ax1.set_title(f"Plan #{plan_id}: Top 10 Creator Allocations ({fmt_inr(allocated_budget)} / {fmt_inr(total_budget)})",
                  fontsize=10.8, fontweight="bold", pad=10, color=NAVY)
    ax1.set_xlim(0, max(amounts) * 1.48)
    ax1.grid(axis="x", linestyle="--", alpha=0.4, color=BORDER)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.xaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda x, _: f"₹{int(x/1000)}k"))

    for bar, amt, ev in zip(bars, amounts, exp_views):
        ax1.text(
            amt + max(amounts) * 0.02,
            bar.get_y() + bar.get_height() / 2,
            f"{fmt_inr(amt)}  ·  {ev/1e3:.0f}k views",
            va="center", ha="left", fontsize=7.6, color=NAVY, fontweight="bold",
        )

    # Right: Plan #1 / #2 / #3 Budget Utilization
    p_labels = [f"Plan #{r[0]}\n({r[3]})" for r in plan_sums]
    p_alloc = [r[1] for r in plan_sums]
    p_rem = [max(0, r[2] - r[1]) for r in plan_sums]
    xp = np.arange(len(p_labels))

    ax2.bar(xp, p_alloc, color=EMERALD, width=0.55, label="Allocated")
    ax2.bar(xp, p_rem, bottom=p_alloc, color=SLATE_LIGHT, edgecolor=BORDER, width=0.55, label="Unspent buffer")
    ax2.axhline(1_000_000, color=NAVY, linestyle="--", linewidth=1.1, label="₹10,00,000 cap")
    ax2.set_xticks(xp)
    ax2.set_xticklabels(p_labels, fontsize=9, fontweight="bold", color=NAVY)
    ax2.set_ylim(0, 1_180_000)
    ax2.set_ylabel("Budget (INR)", fontsize=9.5, fontweight="bold")
    ax2.set_title("Budget Utilization Across Plans", fontsize=10.8, fontweight="bold", pad=10, color=NAVY)
    ax2.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda y, _: f"₹{int(y/100000)}L"))
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(axis="y", linestyle="--", alpha=0.4, color=BORDER)
    ax2.set_axisbelow(True)
    ax2.legend(loc="lower center", fontsize=7.6, frameon=True, facecolor="white", edgecolor=BORDER)

    for i, a in enumerate(p_alloc):
        ax2.text(i, a + 22_000, fmt_inr(a), ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=NAVY)

    fig.tight_layout(w_pad=2.5)
    out = OUT_DIR / "fig2_budget_allocation.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    print(f"Saved {out}")


def fig3_model_performance(ev: dict) -> None:
    ii = ev["influencer_intel"]
    sp = ev["spending_plan"]["totals"]
    ca = ev["campaign_auditor"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6), gridspec_kw={"width_ratios": [1.05, 1.25]})

    # Left: Influencer Intel MAE vs Usual-Result Baseline + 80% Conformal Coverage Badge
    cats = ["Seen Creators\n(11,791 posts)", "Unseen Creators\n(full, 1,481 posts)", "Unseen Creators\n(3-post cold start)"]
    model_mae = [
        ii["seen_later_posts"]["mae_model"],
        ii["unseen_full_history"]["mae_model"],
        ii["unseen_3post_cold_start"]["mae_model"],
    ]
    base_mae = [
        ii["seen_later_posts"]["mae_usual_baseline"],
        ii["unseen_full_history"]["mae_usual_baseline"],
        ii["unseen_3post_cold_start"]["mae_usual_baseline"],
    ]
    x = np.arange(len(cats))
    w = 0.34
    b1 = ax1.bar(x - w / 2, base_mae, width=w, color=SLATE, label="Usual-result baseline (0)")
    b2 = ax1.bar(x + w / 2, model_mae, width=w, color=BLUE, label="Influencer Intel (Ours)")

    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=8.4, color=NAVY)
    ax1.set_ylabel("MAE on log((views+1)/(usual+1))  ↓ lower is better", fontsize=9.0, fontweight="bold")
    ax1.set_title("Influencer Intel Accuracy vs. Baseline", fontsize=10.8, fontweight="bold", pad=10, color=NAVY)
    ax1.set_ylim(0, 1.08)
    ax1.grid(axis="y", linestyle="--", alpha=0.4, color=BORDER)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor="white", edgecolor=BORDER)

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.4f}",
                     ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=NAVY)

    # Clear callout badge for conformal 80% CI coverage, Trend Scout & Auditor scores
    cov_pct = ii["combined_test_coverage_80"] * 100
    ts = ev["trend_scout"]
    ax1.text(
        0.5, 0.07,
        f"80% CQR: {cov_pct:.1f}% ({ii['combined_test_width']:.2f}<{ii['baseline_interval_width']:.2f}) · Trend: {ts['avg_model_hits']:.1f}/10 · Audit: {ca['avg_caught_total']:.2f}/10",
        transform=ax1.transAxes, ha="center", va="center",
        fontsize=7.1, fontweight="bold", color=NAVY,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=EMERALD_LIGHT, edgecolor=EMERALD, lw=1.0),
    )

    # Right: 5-Date Spending Plan Realized Views + Per-Agent Ablation
    plan_labels = [
        "Most-Followed\nBaseline",
        "Planner Only\n(No Agents)",
        "− Campaign\nAuditor",
        "− Influencer\nIntel",
        "Full Multi-Agent\nPlan (Ours)",
    ]
    vals_m = [
        sp["most_followed_baseline"] / 1e6,
        sp["planner_baseline_no_agents"] / 1e6,
        sp["ablation_no_campaign_auditor"] / 1e6,
        sp["ablation_no_influencer_intel"] / 1e6,
        sp["full_agents"] / 1e6,
    ]
    colors = [SLATE, SLATE, AMBER, AMBER, EMERALD]
    xb = np.arange(len(plan_labels))
    bars2 = ax2.bar(xb, vals_m, color=colors, width=0.58)
    ax2.set_xticks(xb)
    ax2.set_xticklabels(plan_labels, fontsize=8.0, color=NAVY)
    ax2.set_ylabel("Total Realized Views (Millions, 5 Plan Dates)", fontsize=9.0, fontweight="bold")
    ax2.set_title("Spending Plan Performance & Ablation (Real Audit)", fontsize=10.8, fontweight="bold", pad=10, color=NAVY)
    ymax = max(vals_m) * 1.40
    ax2.set_ylim(0, ymax)
    ax2.grid(axis="y", linestyle="--", alpha=0.4, color=BORDER)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    for bar, v in zip(bars2, vals_m):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + ymax * 0.015, f"{v:.2f}M",
                 ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=NAVY)

    full_v = sp["full_agents"]
    pct_fol = (full_v - sp["most_followed_baseline"]) / max(1, sp["most_followed_baseline"]) * 100
    pct_pln = (full_v - sp["planner_baseline_no_agents"]) / max(1, sp["planner_baseline_no_agents"]) * 100
    ax2.annotate(
        f"{full_v:,} views\n({pct_fol:+.1f}% vs Followers · {pct_pln:+.1f}% vs Planner)",
        xy=(4, vals_m[4] + ymax * 0.065), xytext=(1.5, ymax * 0.90),
        ha="center", va="center", fontsize=7.5, fontweight="bold", color=NAVY,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=EMERALD_LIGHT, edgecolor=EMERALD, lw=1.1),
        arrowprops=dict(arrowstyle="-|>", color=EMERALD, lw=1.3, connectionstyle="arc3,rad=-0.12"),
    )

    fig.tight_layout(w_pad=2.5)
    out = OUT_DIR / "fig3_model_performance.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    print(f"Saved {out}")


def fig4_data_overview(con: sqlite3.Connection) -> None:
    cur = con.cursor()
    band_rows = cur.execute(
        "SELECT price_band, COUNT(*) FROM creators GROUP BY price_band ORDER BY price_band"
    ).fetchall()
    cat_rows = cur.execute(
        "SELECT category, COUNT(*) AS cnt FROM creators GROUP BY category ORDER BY cnt DESC LIMIT 10"
    ).fetchall()

    band_names = {
        1: "Band 1\n10k–49.9k\n(₹12k/post)",
        2: "Band 2\n50k–249.9k\n(₹40k/post)",
        3: "Band 3\n250k–999.9k\n(₹1.2L/post)",
        4: "Band 4\n1M+ subs\n(₹3L/post)",
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), gridspec_kw={"width_ratios": [1.0, 1.35]})

    # Left: Price Band distribution
    blabels = [band_names.get(r[0], f"Band {r[0]}") for r in band_rows]
    bcounts = [r[1] for r in band_rows]
    xb = np.arange(len(blabels))
    bcolors = [BLUE, BLUE, NAVY, EMERALD]
    bars1 = ax1.bar(xb, bcounts, color=bcolors, width=0.58)
    ax1.set_xticks(xb)
    ax1.set_xticklabels(blabels, fontsize=8.3, color=NAVY)
    ax1.set_ylabel("Number of Creators", fontsize=9.5, fontweight="bold")
    ax1.set_title("Creator Distribution by Rate-Card Tier (4/5 Bands)", fontsize=10.6, fontweight="bold", pad=10, color=NAVY)
    ax1.set_ylim(0, max(bcounts) * 1.22)
    ax1.grid(axis="y", linestyle="--", alpha=0.4, color=BORDER)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    for bar, c in zip(bars1, bcounts):
        ax1.text(bar.get_x() + bar.get_width() / 2, c + 4, f"{c}\n({c/5:.1f}%)",
                 ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=NAVY)

    # Right: Top 10 Categories by Creator Count
    clabels = [r[0].title() for r in cat_rows][::-1]
    ccounts = [r[1] for r in cat_rows][::-1]
    yc = np.arange(len(clabels))
    bars2 = ax2.barh(yc, ccounts, color=NAVY, height=0.66)
    ax2.set_yticks(yc)
    ax2.set_yticklabels(clabels, fontsize=8.6, color=NAVY)
    ax2.set_xlabel("Creators (Total: 500 creators · 120,502 posts · 2017–2019)", fontsize=9.0, fontweight="bold")
    ax2.set_title("Top 10 Content Categories in YouNiverse Subset", fontsize=10.6, fontweight="bold", pad=10, color=NAVY)
    ax2.set_xlim(0, max(ccounts) * 1.2)
    ax2.grid(axis="x", linestyle="--", alpha=0.4, color=BORDER)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    for bar, c in zip(bars2, ccounts):
        ax2.text(c + 1.8, bar.get_y() + bar.get_height() / 2, f"{c} creators",
                 va="center", ha="left", fontsize=7.9, fontweight="bold", color=SLATE)

    fig.tight_layout(w_pad=2.5)
    out = OUT_DIR / "fig4_data_overview.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    print(f"Saved {out}")


def main() -> None:
    con = sqlite3.connect(str(DB_PATH))
    cur = con.cursor()
    n_creators = cur.execute("SELECT COUNT(*) FROM creators").fetchone()[0]
    n_posts = cur.execute("SELECT COUNT(*) FROM posts").fetchone()[0]
    n_topics = cur.execute("SELECT COUNT(*) FROM topic_trends").fetchone()[0]

    with open(EVAL_PATH, encoding="utf-8") as f:
        ev = json.load(f)

    fig1_architecture(n_creators, n_posts, n_topics)
    fig2_budget_allocation(con)
    fig3_model_performance(ev)
    fig4_data_overview(con)
    con.close()
    print(f"\nAll 4 report figures generated at 300 DPI in: {OUT_DIR}")


if __name__ == "__main__":
    main()
