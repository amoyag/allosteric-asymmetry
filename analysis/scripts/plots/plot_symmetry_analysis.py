#!/usr/bin/env python3
"""Figures for H1: symmetry analysis of allosteric-sensitive attention heads.

Usage:
    python plots/plot_symmetry_analysis.py --target L   (default)
    python plots/plot_symmetry_analysis.py --target G

Reads:
    analysis/data/processed/symmetry_analysis_heads_{L|G}.csv
    analysis/data/processed/a2a_attention_maps.pt  (for heatmap only)

Outputs:
    paper/figures/fig_attention_symmetry_{L|G}_v2.png
    paper/figures/fig_attention_asymmetry_map_{L|G}_v2.png
    paper/figures/fig_impact_vs_asymmetry_{L|G}_v2.png

Run run_symmetry_analysis.py --target {L|G} first to generate the CSV.
"""

import argparse
import logging
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from pathlib import Path
from typing import List

L_SITE: List[int] = [88, 246, 253]   # T88^3.36, W246^6.48, N253^6.55
G_SITE: List[int] = [102, 224, 288]  # R102^3.50, T224^6.26, Y288^7.53

SCRIPT_DIR = Path(__file__).parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent.parent
PROCESSED_DIR = PROJECT_ROOT / "analysis" / "data" / "processed"
FIGURES_DIR = PROJECT_ROOT / "paper" / "figures"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

COLOR_SENSITIVE = "#E74C3C"
COLOR_BACKGROUND = "#95A5A6"


def load_heads(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df["sensitive"] = df["sensitive"].astype(bool)
    return df


def fig_scatter_all_heads(df: pd.DataFrame, target_name: str, out_path: Path) -> None:
    """Scatter: asymmetry norm for all 660 heads; sensitive heads in red."""
    asym = df["asym_norm"].values
    sensitive = df["sensitive"].values
    colors = np.where(sensitive, COLOR_SENSITIVE, COLOR_BACKGROUND)

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.scatter(np.arange(len(asym)), asym, c=colors, alpha=0.6, s=20, edgecolor="none")

    mean_s = asym[sensitive].mean()
    mean_ns = asym[~sensitive].mean()
    ax.axhline(mean_s, color=COLOR_SENSITIVE, linestyle="--", linewidth=1.5,
               label=f"Mean sensitive: {mean_s:.4f}  (n={sensitive.sum()})")
    ax.axhline(mean_ns, color=COLOR_BACKGROUND, linestyle="--", linewidth=1.5,
               label=f"Mean non-sensitive: {mean_ns:.4f}  (n={(~sensitive).sum()})")

    ax.set_xlabel("Head index (layer × 20 + head)")
    ax.set_ylabel(r"$\|A - A^\top\|_F \;/\; \|A\|_F$")
    ax.set_title(f"Attention head asymmetry — ESM-2 esm2_t33_650M_UR50D\n"
                 f"Target: {target_name}")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    log.info("Saved: %s", out_path)


def fig_heatmap_top_head(
    df: pd.DataFrame,
    attn_cache: Path,
    target_sites: List[int],
    target_name: str,
    out_path: Path,
) -> None:
    """Heatmap pair (raw + |A − Aᵀ|) for the most asymmetric sensitive head."""
    sens_df = df[df["sensitive"]]
    if sens_df.empty:
        log.warning("No sensitive heads — skipping heatmap.")
        return

    top_row = sens_df.loc[sens_df["asym_norm"].idxmax()]
    l_top, h_top = int(top_row["layer"]), int(top_row["head"])
    log.info("Top head: layer=%d head=%d  asym=%.4f", l_top, h_top, top_row["asym_norm"])

    attn = torch.load(attn_cache, weights_only=True)
    A = attn[l_top, h_top].float().numpy()

    # Crop a window around target sites
    window = 20
    site_min = max(0, min(target_sites) - 1 - window)
    site_max = min(A.shape[0], max(target_sites) - 1 + window)
    A_crop = A[site_min:site_max, site_min:site_max]
    asym_crop = np.abs(A_crop - A_crop.T)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    sns.heatmap(A_crop, cmap="viridis", ax=axes[0], cbar_kws={"label": "Attention weight"})
    axes[0].set_title(f"A[{l_top},{h_top}] — Raw attention\n(residues {site_min + 1}–{site_max})")
    axes[0].set_xlabel("Position")
    axes[0].set_ylabel("Position")

    sns.heatmap(asym_crop, cmap="RdYlBu_r", ax=axes[1], cbar_kws={"label": r"$|A_{ij} - A_{ji}|$"})
    axes[1].set_title(f"|A − Aᵀ| — Asymmetry map\n(residues {site_min + 1}–{site_max})")
    axes[1].set_xlabel("Position")
    axes[1].set_ylabel("Position")

    # Mark target site residues
    for site in target_sites:
        idx = site - 1 - site_min
        if 0 <= idx < (site_max - site_min):
            for ax in axes:
                ax.axhline(idx, color="red", linewidth=0.6, alpha=0.6)
                ax.axvline(idx, color="red", linewidth=0.6, alpha=0.6)

    plt.suptitle(f"Target: {target_name} = {target_sites}", fontsize=10, y=1.01)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    log.info("Saved: %s", out_path)


def fig_impact_vs_asym(df: pd.DataFrame, target_name: str, out_path: Path) -> None:
    """Scatter: allosteric impact score vs. asymmetry norm for all 660 heads."""
    asym = df["asym_norm"].values
    imp = df["impact"].values
    sensitive = df["sensitive"].values

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.scatter(asym[~sensitive], imp[~sensitive],
               c=COLOR_BACKGROUND, alpha=0.4, s=25, label="Non-sensitive", edgecolor="none")
    ax.scatter(asym[sensitive], imp[sensitive],
               c=COLOR_SENSITIVE, alpha=0.75, s=45,
               label=f"Sensitive (top 5%, n={sensitive.sum()})", edgecolor="none")

    ax.set_xlabel(r"Asymmetry norm $\|A - A^\top\|_F \;/\; \|A\|_F$")
    ax.set_ylabel("Allosteric impact score")
    ax.set_title(f"Impact score vs. asymmetry norm — Target: {target_name}")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    log.info("Saved: %s", out_path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", choices=["L", "G"], default="L",
                        help="Which target site run to plot (L or G)")
    args = parser.parse_args()
    target_sites = L_SITE if args.target == "L" else G_SITE
    target_name = f"{args.target}_SITE"
    t = args.target

    csv_path = PROCESSED_DIR / f"symmetry_analysis_heads_{t}.csv"
    if not csv_path.exists():
        log.error("CSV not found: %s — run run_symmetry_analysis.py --target %s first.",
                  csv_path, t)
        return

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    df = load_heads(csv_path)
    log.info("Loaded %d heads from %s", len(df), csv_path)

    fig_scatter_all_heads(df, target_name, FIGURES_DIR / f"fig_attention_symmetry_{t}_v2.png")
    fig_heatmap_top_head(df, PROCESSED_DIR / "a2a_attention_maps.pt",
                         target_sites, target_name,
                         FIGURES_DIR / f"fig_attention_asymmetry_map_{t}_v2.png")
    fig_impact_vs_asym(df, target_name, FIGURES_DIR / f"fig_impact_vs_asymmetry_{t}_v2.png")


if __name__ == "__main__":
    main()
