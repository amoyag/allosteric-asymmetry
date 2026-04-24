#!/usr/bin/env python3
"""Fig 5 — Column-sink robustness check.

Reads:
    analysis/data/processed/pathway_columnsink_cleanup.csv

Outputs:
    paper/figures/fig_columnsink_robustness_v1.png

Run pathway_columnsink_cleanup.py first.
"""

import logging
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import binomtest

SCRIPT_DIR = Path(__file__).parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent.parent
PROCESSED_DIR = PROJECT_ROOT / "analysis" / "data" / "processed"
FIGURES_DIR = PROJECT_ROOT / "paper" / "figures"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

COLOR_POS = "#E74C3C"   # L→G
COLOR_NEG = "#3498DB"   # G→L


def _binomial_p(n_pos: int, n_total: int) -> float:
    return binomtest(n_pos, n_total, 0.5, alternative="greater").pvalue


def main() -> None:
    csv_path = PROCESSED_DIR / "pathway_columnsink_cleanup.csv"
    if not csv_path.exists():
        log.error("CSV not found: %s — run pathway_columnsink_cleanup.py first.", csv_path)
        return

    df = pd.read_csv(csv_path)
    df["in_top_k"] = df["in_top_k"].astype(bool)
    df["in_top_k_cleaned"] = df["in_top_k_cleaned"].astype(bool)

    # Before-cleanup counts (original top-33)
    orig = df[df["in_top_k"]]
    n_orig = len(orig)
    n_pos_orig = int((orig["delta"] > 0).sum())
    n_neg_orig = n_orig - n_pos_orig
    p_orig = _binomial_p(n_pos_orig, n_orig)

    # After-cleanup counts (cleaned top-k)
    cleaned = df[df["in_top_k_cleaned"]]
    n_cleaned = len(cleaned)
    n_pos_cleaned = int((cleaned["delta"] > 0).sum())
    n_neg_cleaned = n_cleaned - n_pos_cleaned
    p_cleaned = _binomial_p(n_pos_cleaned, n_cleaned)

    log.info("Before: n=%d  L→G=%d  G→L=%d  p=%.2e", n_orig, n_pos_orig, n_neg_orig, p_orig)
    log.info("After:  n=%d  L→G=%d  G→L=%d  p=%.2e", n_cleaned, n_pos_cleaned, n_neg_cleaned, p_cleaned)

    # ── Figure — four bars: before/after × L→G/G→L ───────────────────────────
    fig, ax = plt.subplots(figsize=(7, 5))

    bar_width = 0.35
    x = np.array([0.0, 1.0])   # two groups: before, after

    bars_pos = ax.bar(
        x - bar_width / 2,
        [n_pos_orig, n_pos_cleaned],
        width=bar_width,
        color=COLOR_POS, alpha=0.85,
        label="L→G (δ > 0)",
    )
    bars_neg = ax.bar(
        x + bar_width / 2,
        [n_neg_orig, n_neg_cleaned],
        width=bar_width,
        color=COLOR_NEG, alpha=0.85,
        label="G→L (δ < 0)",
    )

    # Annotate counts inside bars
    for bar, val in zip(bars_pos, [n_pos_orig, n_pos_cleaned]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() / 2,
            str(val), ha="center", va="center",
            fontsize=13, fontweight="bold", color="white",
        )
    for bar, val in zip(bars_neg, [n_neg_orig, n_neg_cleaned]):
        if val > 0:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() / 2,
                str(val), ha="center", va="center",
                fontsize=13, fontweight="bold", color="white",
            )

    # Annotate binomial p above each group
    def _fmt_p(p: float) -> str:
        if p < 1e-10:
            return f"$p < 10^{{-10}}$"
        exp = int(np.floor(np.log10(p)))
        mant = p / 10**exp
        return f"$p = {mant:.1f} \\times 10^{{{exp}}}$"

    top_orig = max(n_pos_orig, n_neg_orig)
    top_cleaned = max(n_pos_cleaned, n_neg_cleaned)

    ax.text(0, top_orig + 0.8, _fmt_p(p_orig), ha="center", va="bottom", fontsize=10)
    ax.text(1, top_cleaned + 0.8, _fmt_p(p_cleaned), ha="center", va="bottom", fontsize=10)

    ax.set_xticks(x)
    ax.set_xticklabels(
        [f"Before cleanup\n(top {n_orig} heads)", f"After cleanup\n(top {n_cleaned} heads, no sinks)"],
        fontsize=11,
    )
    ax.set_ylabel("Number of heads", fontsize=11)
    ax.set_title("H_pathway sign coherence: before and after column-sink exclusion", fontsize=11)
    ax.legend(fontsize=10)
    ax.set_ylim(0, max(top_orig, top_cleaned) + 4)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    out_path = FIGURES_DIR / "fig_columnsink_robustness_v1.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    log.info("Saved: %s", out_path)


if __name__ == "__main__":
    main()
