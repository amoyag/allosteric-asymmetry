#!/usr/bin/env python3
"""Plot C3 shuffle control: per-shuffle Cohen's d vs. original sequence value.

Reads:  analysis/data/processed/control_shuffle_N20.csv
Writes: paper/figures/fig_control_shuffle_v1.png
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
    csv_path = PROCESSED_DIR / "control_shuffle_N20.csv"
    if not csv_path.exists():
        log.error("Data not found: %s — run control_shuffle.py first", csv_path)
        return

    df = pd.read_csv(csv_path)
    shuffled_d = df[df["label"] == "shuffled"]["cohens_d"].values
    d_real = float(df[df["label"] == "original"]["cohens_d"].iloc[0])
    p_emp = float((shuffled_d >= d_real).sum()) / len(shuffled_d)

    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(shuffled_d))
    ax.scatter(x, shuffled_d, color="#95A5A6", s=65, zorder=3,
               label=f"Shuffled sequences ($N={len(shuffled_d)}$)")
    ax.axhline(d_real, color="#E74C3C", linewidth=2,
               label=f"Observed $d$ = {d_real:.3f}  ($p_{{\\mathrm{{emp}}}}$ = {p_emp:.3f})")
    ax.axhline(float(shuffled_d.mean()), color="#7F8C8D", linewidth=1.5, linestyle="--",
               label=f"Shuffle mean $d$ = {shuffled_d.mean():.3f}")
    ax.set_xlabel("Shuffle index", fontsize=12)
    ax.set_ylabel("Cohen's $d$ (top-5% heads vs. background)", fontsize=12)
    ax.set_title("C3 — Sequence-shuffle control", fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    out = FIGURES_DIR / "fig_control_shuffle_v1.png"
    plt.tight_layout()
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    log.info("Saved: %s", out)


if __name__ == "__main__":
    main()
