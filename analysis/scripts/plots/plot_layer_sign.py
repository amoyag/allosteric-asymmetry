#!/usr/bin/env python3
"""Layer-stratified sign analysis of H_pathway directionality.

For each of the 33 ESM-2 layers, shows how many of the global top-33 heads
(by |δ|) reside in that layer, coloured by dominant direction (L→G vs G→L).
A second panel shows the fraction of all 20 heads per layer with δ > 0.

v2 polish (over v1):
  - grey shaded band layers 0–7 (early, chance-level)
  - yellow shaded band layers 8–32 (late, 62.8%, p≪10⁻⁸)
  - overall annotation: 59.5%, p=5.3×10⁻⁷ on all 660 heads
  - layer 5 bar slightly transparent with note (early outlier, 30% δ>0, n.s.)

Reads:
    analysis/data/processed/pathway_directionality_heads.csv

Outputs:
    paper/figures/fig_layer_sign_v2.png

Run pathway_directionality.py first.
"""

import logging
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path

SCRIPT_DIR = Path(__file__).parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent.parent
PROCESSED_DIR = PROJECT_ROOT / "analysis" / "data" / "processed"
FIGURES_DIR = PROJECT_ROOT / "paper" / "figures"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

COLOR_POS = "#E74C3C"   # L→G (δ > 0)
COLOR_NEG = "#3498DB"   # G→L (δ < 0)
COLOR_ALL = "#BDC3C7"


def main() -> None:
    csv_path = PROCESSED_DIR / "pathway_directionality_heads.csv"
    if not csv_path.exists():
        log.error("CSV not found: %s — run pathway_directionality.py first.", csv_path)
        return

    df = pd.read_csv(csv_path)
    df["in_top_k"] = df["in_top_k"].astype(bool)
    n_layers = df["layer"].max() + 1
    layers = np.arange(n_layers)

    # Per-layer aggregation
    layer_stats = []
    for l in layers:
        ldf = df[df["layer"] == l]
        top = ldf[ldf["in_top_k"]]
        n_top = len(top)
        n_pos = int((top["delta"] > 0).sum())
        n_neg = n_top - n_pos
        frac_pos_all = float((ldf["delta"] > 0).mean())  # fraction of all 20 heads L→G
        mean_abs_delta = float(ldf["abs_delta"].mean())
        layer_stats.append({
            "layer": l,
            "n_top": n_top,
            "n_pos": n_pos,
            "n_neg": n_neg,
            "frac_pos_all": frac_pos_all,
            "mean_abs_delta": mean_abs_delta,
        })

    stats = pd.DataFrame(layer_stats)

    # Log summary
    log.info("Top-k heads per layer (L→G / G→L):")
    for _, row in stats[stats["n_top"] > 0].iterrows():
        log.info("  Layer %2d: %d heads  (%d L→G, %d G→L)  frac_all_L→G=%.2f",
                 int(row["layer"]), int(row["n_top"]),
                 int(row["n_pos"]), int(row["n_neg"]), row["frac_pos_all"])

    # Early / late split (0-indexed layers)
    EARLY_MAX = 7    # layers 0–7 inclusive  (chance zone)
    LATE_MIN = 8     # layers 8–32 inclusive (signal zone)

    # ── Figure ─────────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True,
                             gridspec_kw={"height_ratios": [2, 1]})

    def _add_bands(ax: plt.Axes, y_max: float) -> None:
        """Shade early (grey) and late (yellow) layer bands."""
        ax.axvspan(-0.5, EARLY_MAX + 0.5, color="#BDBDBD", alpha=0.18, zorder=0)
        ax.axvspan(LATE_MIN - 0.5, layers[-1] + 0.5, color="#FFF9C4", alpha=0.35, zorder=0)
        ax.text(
            EARLY_MAX / 2, y_max * 0.97, "early\n(chance, 49.4%)",
            ha="center", va="top", fontsize=8, color="#555555",
        )
        ax.text(
            (LATE_MIN + layers[-1]) / 2, y_max * 0.97, r"late ($62.8\%$, $p \ll 10^{-8}$)",
            ha="center", va="top", fontsize=8, color="#7B1515",
        )

    # Panel 1: stacked bar — top-k heads per layer, coloured by sign
    ax = axes[0]
    top1 = max(int((stats["n_pos"] + stats["n_neg"]).max()), 1)
    _add_bands(ax, top1 + 1)
    ax.bar(layers, stats["n_pos"], color=COLOR_POS, alpha=0.85, label=r"L→G ($\delta > 0$)")
    ax.bar(layers, stats["n_neg"], bottom=stats["n_pos"], color=COLOR_NEG,
           alpha=0.85, label=r"G→L ($\delta < 0$)")
    ax.set_ylabel("Count of global top-33 heads in layer", fontsize=10)
    ax.set_title(r"Layer distribution of H_pathway top-33 heads by sign of $\delta$", fontsize=11)
    ax.legend(fontsize=9)
    ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
    ax.grid(axis="y", alpha=0.3)

    # Panel 2: fraction of all 20 heads per layer with δ > 0
    ax2 = axes[1]
    _add_bands(ax2, 1.0)

    # Bars with layer-5 highlighted
    bar_colors = [COLOR_POS] * len(layers)
    bar_alphas = [0.6] * len(layers)
    bar_alphas[5] = 0.25   # layer 5 — early outlier, not significant after Bonferroni

    for l, frac, col, alp in zip(layers, stats["frac_pos_all"], bar_colors, bar_alphas):
        ax2.bar(l, frac, color=col, alpha=alp)

    ax2.axhline(0.5, color="black", linestyle="--", linewidth=0.8, label="Chance (0.5)")
    ax2.set_ylabel("Fraction of all heads\nwith δ > 0 (L→G)", fontsize=10)
    ax2.set_xlabel("Layer", fontsize=10)
    ax2.set_ylim(0, 1.05)
    ax2.legend(fontsize=8, loc="upper left")
    ax2.grid(axis="y", alpha=0.3)

    # Layer-5 note
    ax2.annotate(
        "L5: 30%\n(n.s.)",
        xy=(5, stats.loc[stats["layer"] == 5, "frac_pos_all"].values[0]),
        xytext=(7, 0.18),
        fontsize=7, color="#888888",
        arrowprops=dict(arrowstyle="->", color="#888888", lw=0.8),
    )

    # Overall annotation bottom-right
    ax2.text(
        0.98, 0.05,
        r"All 660 heads: $59.5\%$ $\delta > 0$, $p = 5.3 \times 10^{-7}$",
        transform=ax2.transAxes, ha="right", va="bottom", fontsize=9,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", alpha=0.9),
    )

    plt.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    out_path = FIGURES_DIR / "fig_layer_sign_v2.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    log.info("Saved: %s", out_path)

    # Print per-layer summary to stdout for the report
    print("\nLayer-sign summary (layers with ≥1 top-k head):")
    print(f"{'Layer':>6} {'n_top':>6} {'n_L→G':>6} {'n_G→L':>6} {'frac_all_L→G':>14}")
    for _, row in stats[stats["n_top"] > 0].iterrows():
        print(f"{int(row['layer']):>6} {int(row['n_top']):>6} {int(row['n_pos']):>6} "
              f"{int(row['n_neg']):>6} {row['frac_pos_all']:>14.3f}")


if __name__ == "__main__":
    main()
