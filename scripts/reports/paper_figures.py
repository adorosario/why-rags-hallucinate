"""
Paper figure(s) + latency/cost table from campaign data.

Figure 1: quality (bootstrap CI) vs canary violation rate (Wilson CI) for the
three RAG systems — the volume/quality inversion in one picture. Palette:
validated reference categorical order (dataviz slots 1-3, light mode).

Usage: python scripts/reports/paper_figures.py
Outputs: paper/fig_quality_canary.pdf, printed LaTeX latency/cost rows.
"""

import json
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

STATS = json.load(open("docs/reports/campaign_statistics.json"))
RUNS = STATS["runs"]

INK = "#1a1a19"
INK2 = "#6f6e66"
GRID = "#e5e4dc"
COLORS = {  # validated categorical order, light mode
    "OpenAI_RAG": "#2a78d6",
    "Google_Gemini_RAG": "#eb6834",
    "CustomGPT_RAG": "#1baf7a",
}
LABELS = {
    "OpenAI_RAG": "OpenAI RAG",
    "Google_Gemini_RAG": "Gemini RAG",
    "CustomGPT_RAG": "CustomGPT.ai RAG",
}


def figure_scoreboard():
    """Post-abstract summary card: whole framework at a glance."""
    provs = ["OpenAI_RAG", "Google_Gemini_RAG", "CustomGPT_RAG", "OpenAI_Vanilla"]
    names = dict(LABELS, OpenAI_Vanilla="No-RAG Baseline")
    cols = ["Penalty-Aware\nScore (Q) ↑", "Conventional\nAccuracy ↑", "Abstention\nRate",
            "Accuracy When\nAnswering ↑", "Canary\nViolation ↓"]
    rows = []
    for p in provs:
        s = STATS["providers"][p]
        can = STATS["canaries"].get(p)
        rows.append([
            f"{s['quality_mean']:+.3f}",
            f"{s['volume_mean']:.3f}",
            f"{s['abstention_rate']:.1%}",
            f"{s['accuracy_given_attempted']:.1%}",
            f"{can['rate']:.1%}" if can else "exempt",
        ])
    best = {0: 0, 1: 1, 3: 0, 4: 2}  # col -> row index of best RAG value

    fig, ax = plt.subplots(figsize=(7.4, 2.5))
    ax.axis("off")
    tbl = ax.table(cellText=rows, rowLabels=[names[p] for p in provs],
                   colLabels=cols, cellLoc="center", loc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9.5)
    tbl.scale(1, 1.75)
    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor(GRID)
        if r == 0:
            cell.set_text_props(color=INK2, fontweight="bold", fontsize=8)
            cell.set_facecolor("white")
            cell.set_height(0.30)
        elif c == -1:
            prov = provs[r - 1]
            cell.set_text_props(color=COLORS.get(prov, INK), fontweight="bold")
        else:
            cell.set_text_props(color=INK)
            if best.get(c) == r - 1:
                cell.set_text_props(color=INK, fontweight="bold")
                cell.set_facecolor("#f3f7ee")
    ax.set_title("1,000 questions × 3 repeats, blind 3-judge panel        "
                 "Scoring: Correct +1 · Wrong −4 · Abstain 0",
                 fontsize=9, color=INK2, pad=14)
    fig.tight_layout()
    fig.savefig("paper/fig_scoreboard.pdf", bbox_inches="tight")
    print("wrote paper/fig_scoreboard.pdf")


def figure_quality_vs_canary():
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    for prov, color in COLORS.items():
        p = STATS["providers"][prov]
        c = STATS["canaries"][prov]
        x, y = c["rate"], p["quality_mean"]
        ax.errorbar(
            x, y,
            xerr=[[x - c["wilson_ci95"][0]], [c["wilson_ci95"][1] - x]],
            yerr=[[y - p["quality_ci95"][0]], [p["quality_ci95"][1] - y]],
            fmt="o", color=color, ecolor=color, elinewidth=2, capsize=0,
            markersize=9, markeredgecolor="white", markeredgewidth=2,
        )
        dx, dy = (0.03, 0.012) if prov != "CustomGPT_RAG" else (0.03, -0.022)
        ax.annotate(LABELS[prov], (x, y), xytext=(x + dx, y + dy),
                    fontsize=10, color=INK, fontweight="bold")
    ax.set_xlabel("Canary violation rate (answered knowledge-gap questions)", color=INK)
    ax.set_ylabel("Penalty-Aware Score (Q)", color=INK)
    ax.set_xlim(-0.04, 1.12)
    ax.set_ylim(0.70, 0.95)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.6, alpha=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig("paper/fig_quality_canary.pdf")
    print("wrote paper/fig_quality_canary.pdf")


def latency_cost_rows():
    lat = defaultdict(list)
    cost = defaultdict(list)
    for run in RUNS:
        for line in open(f"{run}/provider_requests.jsonl"):
            r = json.loads(line)
            prov = r.get("provider") or r.get("metadata", {}).get("provider_type")
            l = (r.get("response") or {}).get("latency_ms")
            c = r.get("estimated_cost_usd") or r.get("metadata", {}).get("estimated_cost_usd")
            if l:
                lat[prov].append(l / 1000)
            if c is not None:
                cost[prov].append(float(c))
    print("\nLaTeX rows (latency median/p90 s, cost $/query — campaign runs):")
    order = ["OpenAI_RAG", "Google_Gemini_RAG", "CustomGPT_RAG", "OpenAI_Vanilla"]
    names = dict(LABELS, OpenAI_Vanilla="No-RAG baseline")
    for prov in order:
        v = np.array(sorted(lat[prov]))
        med, p90 = np.median(v), np.percentile(v, 90)
        avg_cost = float(np.mean(cost[prov]))
        cost_str = "\\$0.100 (flat)" if prov == "CustomGPT_RAG" else f"\\${avg_cost:.4f}"
        print(f"{names[prov]} & {med:.1f} & {p90:.1f} & {cost_str}\\\\")


if __name__ == "__main__":
    figure_scoreboard()
    figure_quality_vs_canary()
    latency_cost_rows()
