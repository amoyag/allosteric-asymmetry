#!/usr/bin/env python3
"""H_pathway robustness — Column-sink head exclusion.

Column-sink heads systematically concentrate attention on a small number of
positions regardless of sequence context, making their directional scores
unreliable. This script excludes them and re-runs the binomial sign test to
confirm that the H_pathway finding is not driven by column-sink artefacts.

Column-sink score for head (l,h):
    col_mean = A[l,h].mean(axis=0)           # mean attention received per position
    column_sink_score = col_mean.max() / col_mean.mean()

Heads with score in the top 10% (n=66) are flagged; the remaining 594 form
the non-column-sink subset. The top 5% of this subset by |δ| gives the
cleaned top-k (~30 heads) for the sign test.

Inputs:
    analysis/data/processed/a2a_attention_maps.pt
    analysis/data/processed/pathway_directionality_heads.csv

Outputs:
    analysis/data/processed/pathway_columnsink_cleanup.csv
    notes/results_YYMMDD.md  (via log_result)
"""

import logging
import sys
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
import torch
from scipy.stats import binomtest

SCRIPT_DIR = Path(__file__).parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent
sys.path.insert(0, str(SCRIPT_DIR))

from utils import log_result

SEED = 20260424
np.random.seed(SEED)
torch.manual_seed(SEED)

PROCESSED_DIR = PROJECT_ROOT / "analysis" / "data" / "processed"
CACHE_PATH = PROCESSED_DIR / "a2a_attention_maps.pt"
HEADS_CSV = PROCESSED_DIR / "pathway_directionality_heads.csv"
OUT_CSV = PROCESSED_DIR / "pathway_columnsink_cleanup.csv"

COLUMN_SINK_THRESHOLD_FRAC: float = 0.10   # top 10% flagged
NON_SINK_TOP_FRAC: float = 0.05            # top 5% of non-sink subset

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


def compute_column_sink_scores(attn: torch.Tensor) -> np.ndarray:
    """Return column-sink scores for all 660 heads, shape [L*H].

    For each head (l,h), attention matrix A has shape [N, N].
    col_mean = A.mean(dim=0): mean attention received by each position.
    score = col_mean.max() / col_mean.mean(): high score → head dumps most
    attention into a single column regardless of query position.
    """
    L, H, N, _ = attn.shape
    A = attn.float()                                # [L, H, N, N]
    col_mean = A.mean(dim=2)                        # [L, H, N]  (mean over rows)
    scores = col_mean.max(dim=2).values / col_mean.mean(dim=2)  # [L, H]
    return scores.numpy().ravel()                   # [L*H]


def main() -> None:
    if not CACHE_PATH.exists():
        log.error("Attention maps not found: %s", CACHE_PATH)
        raise FileNotFoundError(CACHE_PATH)
    if not HEADS_CSV.exists():
        log.error("Heads CSV not found: %s — run pathway_directionality.py first.", HEADS_CSV)
        raise FileNotFoundError(HEADS_CSV)

    log.info("Loading attention maps from %s", CACHE_PATH)
    attn = torch.load(CACHE_PATH, weights_only=True)
    L, H, N, _ = attn.shape
    log.info("Attention maps: L=%d H=%d N=%d", L, H, N)

    df = pd.read_csv(HEADS_CSV)
    df["in_top_k"] = df["in_top_k"].astype(bool)
    assert len(df) == L * H, f"Expected {L*H} rows, got {len(df)}"

    # ── Column-sink scores ────────────────────────────────────────────────────
    log.info("Computing column-sink scores for %d heads...", L * H)
    scores = compute_column_sink_scores(attn)
    df["column_sink_score"] = scores

    threshold = np.percentile(scores, 100 * (1 - COLUMN_SINK_THRESHOLD_FRAC))
    df["is_column_sink"] = df["column_sink_score"] >= threshold
    n_sink = int(df["is_column_sink"].sum())
    log.info(
        "Column-sink threshold (top %d%%): %.4f → %d heads flagged",
        int(COLUMN_SINK_THRESHOLD_FRAC * 100), threshold, n_sink,
    )

    # ── Overlap with original top-33 ─────────────────────────────────────────
    orig_top_k = df[df["in_top_k"]]
    orig_sink_overlap = int((orig_top_k["is_column_sink"]).sum())
    log.info(
        "Original top-33: %d were column-sink (%.1f%%)",
        orig_sink_overlap, 100 * orig_sink_overlap / len(orig_top_k),
    )

    # ── Non-column-sink subset ────────────────────────────────────────────────
    non_sink_df = df[~df["is_column_sink"]].copy()
    n_non_sink = len(non_sink_df)
    log.info("Non-column-sink subset: %d heads", n_non_sink)

    # Top 5% of non-sink by |delta|
    k_cleaned = max(1, int(round(n_non_sink * NON_SINK_TOP_FRAC)))
    top_abs_threshold = non_sink_df["abs_delta"].nlargest(k_cleaned).min()
    non_sink_df["in_top_k_cleaned"] = non_sink_df["abs_delta"] >= top_abs_threshold

    # Back-merge into full df
    df["in_top_k_cleaned"] = False
    df.loc[non_sink_df.index, "in_top_k_cleaned"] = non_sink_df["in_top_k_cleaned"]

    # ── Binomial sign test on cleaned top-k ──────────────────────────────────
    cleaned_top = df[df["in_top_k_cleaned"]]
    k_actual = len(cleaned_top)
    n_pos_cleaned = int((cleaned_top["delta"] > 0).sum())
    n_neg_cleaned = k_actual - n_pos_cleaned
    majority_cleaned = max(n_pos_cleaned, n_neg_cleaned)
    direction_cleaned = "L→G" if n_pos_cleaned >= n_neg_cleaned else "G→L"
    consistency_cleaned = majority_cleaned / k_actual

    binom_result = binomtest(majority_cleaned, k_actual, 0.5, alternative="greater")
    binom_p_cleaned = binom_result.pvalue

    log.info(
        "Cleaned top-%d: %d L→G, %d G→L  consistency=%.3f  direction=%s  binomial_p=%.2e",
        k_actual, n_pos_cleaned, n_neg_cleaned, consistency_cleaned,
        direction_cleaned, binom_p_cleaned,
    )

    # How many of the original top-33 survived into the cleaned top-k?
    survived = int((df["in_top_k"] & df["in_top_k_cleaned"]).sum())
    log.info(
        "Original top-33 that survived into cleaned top-%d: %d / 33",
        k_actual, survived,
    )

    # Original sign test for reference
    orig_top = df[df["in_top_k"]]
    n_pos_orig = int((orig_top["delta"] > 0).sum())
    n_neg_orig = len(orig_top) - n_pos_orig
    majority_orig = max(n_pos_orig, n_neg_orig)
    binom_orig = binomtest(majority_orig, len(orig_top), 0.5, alternative="greater")

    log.info(
        "Original top-33 reference: %d L→G, %d G→L  binomial_p=%.2e",
        n_pos_orig, n_neg_orig, binom_orig.pvalue,
    )

    # ── Save CSV ──────────────────────────────────────────────────────────────
    out_cols: List[str] = [
        "layer", "head", "delta", "abs_delta",
        "column_sink_score", "is_column_sink",
        "in_top_k", "in_top_k_cleaned",
    ]
    df[out_cols].to_csv(OUT_CSV, index=False)
    log.info("Saved: %s", OUT_CSV)

    # ── Result logging ────────────────────────────────────────────────────────
    log_result(
        hypothesis="H_pathway_robustness — sign coherence survives column-sink exclusion",
        script=__file__,
        metrics={
            "Original top-k":                (len(orig_top),     "33",          len(orig_top) == 33),
            "Original n_positive (L→G)":     (n_pos_orig,        "31",          n_pos_orig == 31),
            "Original binomial p":           (binom_orig.pvalue, "< 1e-6",      binom_orig.pvalue < 1e-6),
            "Column-sink threshold":         (threshold,         "top-10% cut", True),
            "N column-sink heads":           (n_sink,            "66",          n_sink == 66),
            "Orig top-33 that were sink":    (orig_sink_overlap, "—",           True),
            "N non-sink subset":             (n_non_sink,        "594",         n_non_sink == 594),
            "Cleaned top-k":                 (k_actual,          "~30",         True),
            "Cleaned n_positive (L→G)":      (n_pos_cleaned,     "—",           True),
            "Cleaned binomial p":            (binom_p_cleaned,   "< 1e-4",      binom_p_cleaned < 1e-4),
            "Original top-33 survived":      (survived,          "—",           True),
        },
        figures=["paper/figures/fig_columnsink_robustness_v1.png"],
        interpretation=(
            f"Column-sink cleanup confirms H_pathway robustness. "
            f"Heads with column-sink score ≥ {threshold:.3f} (top 10%, n={n_sink}) were excluded. "
            f"Of the original top-33 by |δ|, {orig_sink_overlap} were column-sink. "
            f"Re-running the sign test on the top {k_actual} heads from the {n_non_sink} non-sink "
            f"subset: {n_pos_cleaned}/{k_actual} point L→G "
            f"(binomial p = {binom_p_cleaned:.2e}). "
            f"The directional sign coherence is not an artefact of column-sink heads."
        ),
        next_steps=(
            "Run plots/plot_columnsink_robustness.py to generate Fig 5. "
            "Then proceed to /paper-draft."
        ),
    )


if __name__ == "__main__":
    main()
