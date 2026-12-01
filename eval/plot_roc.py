"""
Plot held-out ROC curves from eval/results.json to eval/roc.png.

    python eval/plot_roc.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).parent
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # fixed categorical order
TEXT, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def main() -> None:
    report = json.loads((HERE / "results.json").read_text())
    test = report["data"]["test"]

    fig, ax = plt.subplots(figsize=(6.4, 5.6), dpi=200)
    ax.plot([0, 1], [0, 1], color="#b5b5b5", lw=1, ls=(0, (4, 4)), label="Chance (AUC 0.50)")
    for color, r in zip(SERIES, report["results"]):
        lo, hi = r["auc_ci95"]
        # Line style as a second channel besides color: original code dashed.
        style = (0, (5, 2)) if r["name"].startswith("original") else "-"
        ax.plot(r["roc"]["fpr"], r["roc"]["tpr"], color=color, lw=2, ls=style,
                label=f"{r['name']}  AUC {r['auc']:.2f} [{lo:.2f}-{hi:.2f}]")

    # The deployed model's "Elevated concern" cutoff (frozen on train).
    deployed = report["results"][-1]
    op = deployed["at_operating_point"]
    x, y = 1 - op["specificity"], op["sensitivity"]
    ax.scatter([x], [y], s=64, color=SERIES[len(report["results"]) - 1], edgecolor="white", linewidth=2, zorder=5)
    ax.annotate(f"Elevated cutoff\nsens {y:.0%}, spec {op['specificity']:.0%}", (x, y),
                xytext=(0.12, 0.90), fontsize=7.5, color=TEXT,
                arrowprops={"arrowstyle": "-", "color": "#9a9a9a", "lw": 0.8})

    ax.set_xlim(0, 1); ax.set_ylim(0, 1.01); ax.set_aspect("equal")
    ax.set_xlabel("False positive rate (1 - specificity)", color=MUTED, fontsize=9)
    ax.set_ylabel("True positive rate (sensitivity)", color=MUTED, fontsize=9)
    ax.set_title(
        f"Melanoma vs nevus, held-out test set\n"
        f"HAM10000 · {test['images']:,} images / {test['lesions']:,} lesions · "
        f"{test['melanoma_fraction']:.0%} melanoma",
        color=TEXT, fontsize=10, loc="left",
    )
    ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#c8c8c8")
    ax.tick_params(colors=MUTED, labelsize=8)
    leg = ax.legend(loc="lower right", fontsize=7.5, frameon=True, framealpha=0.95, edgecolor=GRID)
    for t in leg.get_texts():
        t.set_color(TEXT)
    fig.tight_layout()
    fig.savefig(HERE / "roc.png", facecolor="white")
    print(HERE / "roc.png")


if __name__ == "__main__":
    main()
