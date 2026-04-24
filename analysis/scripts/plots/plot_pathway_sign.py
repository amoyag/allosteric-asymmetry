#!/usr/bin/env python3
"""Fig 3 — H_pathway directional sign test.

Panel A: scatter of all 660 heads, x=layer, y=δ, sized by |δ|, coloured by sign.
         Top-33 heads drawn with a black edge ring.
Panel B: bar chart, 31 L→G vs 2 G→L, annotated with binomial p.

Reads:
    analysis/data/processed/pathway_directionality_heads.csv

Outputs:
    paper/figures/fig_pathway_sign_v1.png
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

# Pre-computed annotation values
N_POS_TOP33 = 31
N_NEG_TOP33 = 2
BINOM_P_STR = r"binomial $p = 6.5 \times 10^{-8}$"


def main() -> None:
    csv_path = PROCESSED_DIR / "pathway_directionality_heads.csv"
    if not csv_path.exists():
        log.error("CSV not found: %s — run pathway_directionality.py first.", csv_path)
        return

    df = pd.read_csv(csv_path)
    df["in_top_k"] = df["in_top_k"].astype(bool)

    n_all = len(df)
    n_pos_all = int((df["delta"] > 0).sum())
    n_top = df["in_top_k"].sum()
    log.info("All %d heads: %d L→G, %d G→L", n_all, n_pos_all, n_all - n_pos_all)
    log.info("Top-%d heads: %d L→G, %d G→L", n_top,
             int((df[df["in_top_k"]]["delta"] > 0).sum()),
             int((df[df["in_top_k"]]["delta"] < 0).sum()))

    # Scale point sizes: map |δ| to [20, 200] range
    abs_d = df["abs_delta"].values
    size_min, size_max = 15, 200
    abs_norm = (abs_d - abs_d.min()) / (abs_d.max() - abs_d.min() + 1e-12)
    sizes = size_min + abs_norm * (size_max - size_min)

    colors = np.where(df["delta"].values > 0, COLOR_POS, COLOR_NEG)

    # ── Figure ─────────────────────────────────────────────────────────────────
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(13, 6),
                                      gridspec_kw={"width_ratios": [2.5, 1]})

    # Panel A — scatter
    mask_bg = ~df["in_top_k"].values
    mask_top = df["in_top_k"].values

    # Background heads first
    ax_a.scatter(
        df.loc[mask_bg, "layer"], df.loc[mask_bg, "delta"],
        s=sizes[mask_bg], c=colors[mask_bg], alpha=0.45, linewidths=0,
    )
    # Top-33 with black edge ring
    ax_a.scatter(
        df.loc[mask_top, "layer"], df.loc[mask_top, "delta"],
        s=sizes[mask_top], c=colors[mask_top], alpha=0.90,
        edgecolors="black", linewidths=0.8,
    )

    ax_a.axhline(0, color="black", linestyle="--", linewidth=0.8)
    ax_a.set_xlabel("Layer", fontsize=11)
    ax_a.set_ylabel(r"$\delta(l,h) = w_{L \to G} - w_{G \to L}$", fontsize=11)
    ax_a.set_title(
        r"A — Directional score $\delta$ by layer (all 660 heads)", fontsize=11, fontweight="bold",
    )
    ax_a.set_xlim(-0.5, df["layer"].max() + 0.5)
    ax_a.grid(alpha=0.25)

    # Dummy legend for colours
    from matplotlib.patches import Patch
    legend_elems = [
        Patch(facecolor=COLOR_POS, alpha=0.85, label=r"$L \to G$ ($\delta > 0$)"),
        Patch(facecolor=COLOR_NEG, alpha=0.85, label=r"$G \to L$ ($\delta < 0$)"),
    ]
    ax_a.legend(handles=legend_elems, fontsize=9, loc="upper left")
    ax_a.text(
        0.99, 0.01,
        "● top 5% by $|\\delta|$ (black edge)",
        transform=ax_a.transAxes, ha="right", va="bottom", fontsize=8, color="#555555",
    )

    # Panel B — bar chart
    bars = ax_b.bar(
        [0, 1],
        [N_POS_TOP33, N_NEG_TOP33],
        color=[COLOR_POS, COLOR_NEG],
        alpha=0.85,
        width=0.5,
    )
    # Annotate counts inside bars
    for bar, val in zip(bars, [N_POS_TOP33, N_NEG_TOP33]):
        ax_b.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() / 2,
            str(val), ha="center", va="center",
            fontsize=18, fontweight="bold", color="white",
        )

    ax_b.set_xticks([0, 1])
    ax_b.set_xticklabels([r"$L \to G$", r"$G \to L$"], fontsize=12)
    ax_b.set_ylabel("Count of top-33 heads", fontsize=11)
    ax_b.set_title("B — Top-33 sign count", fontsize=11, fontweight="bold")
    ax_b.set_ylim(0, N_POS_TOP33 + 6)
    ax_b.grid(axis="y", alpha=0.3)

    ax_b.text(
        0.5, 0.92,
        f"31 / 33 heads L→G\n{BINOM_P_STR}",
        transform=ax_b.transAxes, ha="center", va="top",
        fontsize=9, color="black",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="lightyellow", alpha=0.9),
    )

    plt.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    out_path = FIGURES_DIR / "fig_pathway_sign_v1.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    log.info("Saved: %s", out_path)


if __name__ == "__main__":
    main()
