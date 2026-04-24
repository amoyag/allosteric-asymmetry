#!/usr/bin/env python3
"""Fig 2 — Three-component decomposition at L and G endpoints.

2 rows (L top, G bottom) × 3 columns (H1 contrast / C1 null / C3 shuffle).
All annotations use the pre-computed values from the spec — no re-computation.

Reads:
    analysis/data/processed/symmetry_analysis_heads_L.csv
    analysis/data/processed/symmetry_analysis_heads_G.csv
    analysis/data/processed/null_random_sites_N10000_L.csv
    analysis/data/processed/null_random_sites_N10000_G.csv
    analysis/data/processed/control_shuffle_N1000_L.csv
    analysis/data/processed/control_shuffle_N1000_G.csv

Outputs:
    paper/figures/fig_three_component_v1.png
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

COLOR_SENSITIVE = "#E74C3C"
COLOR_BG = "#BDC3C7"
COLOR_OBS = "#C0392B"

# Pre-computed annotation values (spec §Fig 2)
ANNOTATIONS = {
    "L": {
        "col_a": {"cohens_d": 0.424, "mw_p_str": r"$d = 0.424$, MW $p = 3.6 \times 10^{-7}$"},
        "col_b": {"null_mean": 0.262, "p_str": r"null mean $d = 0.262$, $p = 0.257$", "obs_d": 0.424},
        "col_c": {
            "shuf_mean": 0.555, "shuf_median": 0.584,
            "p_str": r"shuffle mean $d = 0.555$, median $0.584$, $p = 0.709$",
            "obs_d": 0.424,
        },
    },
    "G": {
        "col_a": {"cohens_d": 0.354, "mw_p_str": r"$d = 0.354$, MW $p = 0.356$"},
        "col_b": {"null_mean": 0.262, "p_str": r"null mean $d = 0.262$, $p = 0.365$", "obs_d": 0.354},
        "col_c": {
            "shuf_mean": 0.527, "shuf_median": 0.558,
            "p_str": r"shuffle mean $d = 0.527$, median $0.558$, $p = 0.734$",
            "obs_d": 0.354,
        },
    },
}


def _plot_col_a(ax: plt.Axes, heads_df: pd.DataFrame, label: str, annot: dict) -> None:
    sensitive = heads_df[heads_df["sensitive"] == True]["asym_norm"]
    non_sensitive = heads_df[heads_df["sensitive"] == False]["asym_norm"]

    ax.hist(non_sensitive, bins=40, color=COLOR_BG, alpha=0.7, label=f"Non-sensitive ($n={len(non_sensitive)}$)")
    ax.hist(sensitive, bins=15, color=COLOR_SENSITIVE, alpha=0.75, label=f"Sensitive ($n={len(sensitive)}$)")

    ax.set_xlabel("Frobenius asymmetry norm", fontsize=9)
    ax.set_ylabel("Count", fontsize=9)
    ax.set_title(f"{label} — H1 impact contrast", fontsize=10, fontweight="bold")
    ax.legend(fontsize=8)
    ax.text(
        0.97, 0.95, annot["mw_p_str"],
        transform=ax.transAxes, ha="right", va="top",
        fontsize=8, bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8),
    )


def _plot_col_b(ax: plt.Axes, null_df: pd.DataFrame, label: str, annot: dict) -> None:
    vals = null_df["cohens_d"].values
    obs_d = annot["obs_d"]

    ax.hist(vals, bins=50, color=COLOR_BG, alpha=0.8, label="Random null (10 000 iter.)")
    ax.axvline(obs_d, color=COLOR_OBS, linewidth=2, label=f"Observed $d = {obs_d}$")

    ax.set_xlabel("Cohen's $d$", fontsize=9)
    ax.set_ylabel("Count", fontsize=9)
    ax.set_title(f"{label} — C1 random-site null", fontsize=10, fontweight="bold")
    ax.legend(fontsize=8)
    ax.text(
        0.97, 0.95, annot["p_str"],
        transform=ax.transAxes, ha="right", va="top",
        fontsize=8, bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8),
    )


def _plot_col_c(ax: plt.Axes, shuf_df: pd.DataFrame, label: str, annot: dict) -> None:
    shuffled = shuf_df[shuf_df["label"] == "shuffled"]["cohens_d"].values
    obs_d = annot["obs_d"]

    ax.hist(shuffled, bins=40, color=COLOR_BG, alpha=0.8, label="Shuffled seq. (1 000 iter.)")
    ax.axvline(obs_d, color=COLOR_OBS, linewidth=2, label=f"Real seq. $d = {obs_d}$")
    ax.axvline(annot["shuf_mean"], color="#7F8C8D", linewidth=1.2,
               linestyle="--", label=f"Shuffle mean $= {annot['shuf_mean']}$")

    ax.set_xlabel("Cohen's $d$", fontsize=9)
    ax.set_ylabel("Count", fontsize=9)
    ax.set_title(f"{label} — C3 sequence shuffle", fontsize=10, fontweight="bold")
    ax.legend(fontsize=8)
    ax.text(
        0.03, 0.95, annot["p_str"],
        transform=ax.transAxes, ha="left", va="top",
        fontsize=8, bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8),
    )


def main() -> None:
    # Load all inputs
    def load(name: str) -> pd.DataFrame:
        p = PROCESSED_DIR / name
        if not p.exists():
            raise FileNotFoundError(p)
        return pd.read_csv(p)

    heads_L = load("symmetry_analysis_heads_L.csv")
    heads_G = load("symmetry_analysis_heads_G.csv")
    null_L  = load("null_random_sites_N10000_L.csv")
    null_G  = load("null_random_sites_N10000_G.csv")
    shuf_L  = load("control_shuffle_N1000_L.csv")
    shuf_G  = load("control_shuffle_N1000_G.csv")

    # Normalise boolean column
    for df in [heads_L, heads_G]:
        df["sensitive"] = df["sensitive"].astype(str).str.lower().map(
            {"true": True, "false": False, "1": True, "0": False}
        ).astype(bool)

    log.info(
        "L: %d sensitive / %d total heads",
        heads_L["sensitive"].sum(), len(heads_L),
    )
    log.info(
        "G: %d sensitive / %d total heads",
        heads_G["sensitive"].sum(), len(heads_G),
    )

    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    fig.suptitle("Three-component decomposition of attention asymmetry at L_SITE and G_SITE",
                 fontsize=12, fontweight="bold", y=1.01)

    row_data = [
        ("L", "L_SITE", heads_L, null_L, shuf_L),
        ("G", "G_SITE", heads_G, null_G, shuf_G),
    ]

    for row_idx, (key, row_label, heads_df, null_df, shuf_df) in enumerate(row_data):
        annot = ANNOTATIONS[key]
        _plot_col_a(axes[row_idx, 0], heads_df, row_label, annot["col_a"])
        _plot_col_b(axes[row_idx, 1], null_df,  row_label, annot["col_b"])
        _plot_col_c(axes[row_idx, 2], shuf_df,  row_label, annot["col_c"])

    # Row labels on the left
    for row_idx, row_label in enumerate(["L_SITE", "G_SITE"]):
        axes[row_idx, 0].set_ylabel(
            f"{row_label}\nCount", fontsize=10, fontweight="bold",
        )

    plt.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    out_path = FIGURES_DIR / "fig_three_component_v1.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    log.info("Saved: %s", out_path)


if __name__ == "__main__":
    main()
