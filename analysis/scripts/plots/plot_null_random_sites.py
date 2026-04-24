#!/usr/bin/env python3
"""Plot C1 null-model results: histogram of Cohen's d with observed value marked.

Reads:  analysis/data/processed/null_random_sites_N1000.csv
Writes: paper/figures/fig_null_random_v1.png
"""

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent.parent
PROCESSED_DIR = PROJECT_ROOT / "analysis" / "data" / "processed"
FIGURES_DIR = PROJECT_ROOT / "paper" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


def main() -> None:
    csv_path = PROCESSED_DIR / "null_random_sites_N1000.csv"
    if not csv_path.exists():
        log.error("Data not found: %s — run null_random_sites.py first", csv_path)
        return

    df = pd.read_csv(csv_path)
    null_d = df[df["label"] == "null"]["cohens_d"].values
    d_obs = float(df[df["label"] == "observed"]["cohens_d"].iloc[0])
    p_emp = float((null_d >= d_obs).sum()) / len(null_d)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(null_d, bins=40, color="#95A5A6", edgecolor="white", alpha=0.85,
            label=f"Null distribution (N=1000 random-site sets)")
    ax.axvline(d_obs, color="#E74C3C", linewidth=2,
               label=f"Observed $d$ = {d_obs:.3f}  ($p_{{\\mathrm{{emp}}}}$ = {p_emp:.3f})")
    ax.set_xlabel("Cohen's $d$ (top-5% heads vs. background, asymmetry norm)", fontsize=12)
    ax.set_ylabel("Count", fontsize=12)
    ax.set_title("C1 — Random-site null model", fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    out = FIGURES_DIR / "fig_null_random_v1.png"
    plt.tight_layout()
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    log.info("Saved: %s", out)


if __name__ == "__main__":
    main()
