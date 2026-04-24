#!/usr/bin/env python3
"""H1 — Symmetry analysis of allosteric-sensitive attention heads.

Identifies ESM-2 heads sensitive to the target site via Allo-Allo impact scoring
(top 5%), computes Frobenius asymmetry norms for all 660 heads, and tests whether
sensitive heads are significantly more asymmetric than background.

Usage:
    python run_symmetry_analysis.py --target L   # L_SITE (default)
    python run_symmetry_analysis.py --target G   # G_SITE

Statistics: Mann-Whitney U, Cohen's d, Pearson r, Spearman ρ (impact vs. asymmetry).

Run analysis/scripts/plots/plot_symmetry_analysis.py --target {L|G} for figures.

Output:
    analysis/data/processed/symmetry_analysis_heads_{L|G}.csv
"""

import argparse
import logging
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
import torch
from scipy import stats

from utils import log_result

L_SITE: List[int] = [88, 246, 253]   # T88^3.36 toggle partner, W246^6.48 toggle switch, N253^6.55
G_SITE: List[int] = [102, 224, 288]  # R102^3.50 DRY motif, T224^6.26, Y288^7.53 NPxxY motif
BINDING_POCKET_EXTENDED: List[int] = [85, 89, 168, 169, 264, 274]

THRESHOLD: float = 0.3
TOP_FRAC: float = 0.05
MODEL_NAME: str = "esm2_t33_650M_UR50D"

A2A_SEQUENCE = (
    "MPIMGSSVYITVELAIAVLAILGNVLVCWAVWLNSNLQNVTNYFVVSLAAADIAVGVLAIPFAIT"
    "ISTGFCAACHGCLFIACFVLVLTQSSIFSLLAIAIDRYIAIRIPLRYNGLVTGTRAKGIIAICWVL"
    "SFAIGLTPMLGWNNCGQPKEGKQHSQGCGEGQVACLFEDVVPMNYMVYFNFFACVLVPLLLMLGVY"
    "LRIFLAARRQLKQMESQPLPGERARSTLQKEVHAAKSLAIIVGLFALCWLPLHIINCFTFFCPDCSH"
    "APLWLMYLAIVLSHTNSVVNPFIYAYRIREFRQTFRKIIRSHVLRQQEPFKA"
)

SCRIPT_DIR = Path(__file__).parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent
PROCESSED_DIR = PROJECT_ROOT / "analysis" / "data" / "processed"
CACHE_PATH = PROCESSED_DIR / "a2a_attention_maps.pt"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


def load_attention_maps(sequence: str) -> torch.Tensor:
    """Return attention maps [L, H, N, N], using on-disk cache if present."""
    if CACHE_PATH.exists():
        log.info("Loading cached attention maps from %s", CACHE_PATH)
        return torch.load(CACHE_PATH, weights_only=True)

    log.info("Running ESM-2 inference for A2A (%d aa)...", len(sequence))
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    log.info("Device: %s", device)

    from esm import pretrained  # noqa: PLC0415
    model, alphabet = pretrained.load_model_and_alphabet(MODEL_NAME)
    model = model.to(device).eval()

    batch_converter = alphabet.get_batch_converter()
    _, _, tokens = batch_converter([("protein", sequence)])
    tokens = tokens.to(device)

    with torch.no_grad():
        results = model(tokens, repr_layers=[model.num_layers], return_contacts=True)

    attn = results["attentions"].squeeze(0).cpu()
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(attn, CACHE_PATH)
    log.info("Saved attention maps → %s  shape=%s", CACHE_PATH, tuple(attn.shape))
    return attn


def compute_asym_norms(attn: torch.Tensor) -> np.ndarray:
    """Frobenius asymmetry norm per head: ||A − Aᵀ||_F / ||A||_F → [L, H]."""
    A = attn.float()
    skew = A - A.permute(0, 1, 3, 2)
    return (skew.flatten(2).norm(dim=-1) / A.flatten(2).norm(dim=-1)).numpy()


def compute_impacts(
    attn: torch.Tensor,
    sites_1indexed: List[int],
    threshold: float = THRESHOLD,
) -> np.ndarray:
    """Impact scores [L, H] for *sites_1indexed* (1-indexed residue positions)."""
    L, H, N, _ = attn.shape
    sites_0indexed = [s - 1 for s in sites_1indexed]
    length_factor = float(np.log2(N / len(sites_0indexed)))

    mask = attn > threshold
    w_total = mask.sum(dim=(-2, -1)).float()

    w_allo = torch.zeros(L, H)
    for s in sites_0indexed:
        w_allo += (attn[:, :, :, s] * mask[:, :, :, s]).sum(dim=-1)

    return torch.where(
        w_total > 0,
        (w_allo / w_total) * length_factor,
        torch.zeros_like(w_total),
    ).numpy()


def cohen_d(a: np.ndarray, b: np.ndarray) -> float:
    """Pooled Cohen's d (a − b)."""
    n_a, n_b = len(a), len(b)
    if n_a < 2 or n_b < 2:
        return float("nan")
    pooled_var = ((n_a - 1) * a.std() ** 2 + (n_b - 1) * b.std() ** 2) / (n_a + n_b - 2)
    pooled_std = float(np.sqrt(pooled_var))
    return float((a.mean() - b.mean()) / pooled_std) if pooled_std > 0 else 0.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", choices=["L", "G"], default="L",
                        help="Site to use as allosteric target (L=L_SITE, G=G_SITE)")
    args = parser.parse_args()
    target_site = L_SITE if args.target == "L" else G_SITE
    target_name = f"{args.target}_SITE"

    attn = load_attention_maps(A2A_SEQUENCE)
    L, H, N, _ = attn.shape
    log.info("Attention maps: L=%d H=%d N=%d", L, H, N)
    log.info("Target: %s = %s", target_name, target_site)

    asym = compute_asym_norms(attn)
    imp = compute_impacts(attn, target_site)

    asym_flat = asym.ravel()
    imp_flat = imp.ravel()

    cutoff = np.quantile(imp_flat, 1.0 - TOP_FRAC)
    sensitive = imp_flat > cutoff
    n_sensitive = int(sensitive.sum())
    n_nonsensitive = int((~sensitive).sum())

    asym_sensitive = asym_flat[sensitive]
    asym_nonsensitive = asym_flat[~sensitive]
    dmu = float(asym_sensitive.mean() - asym_nonsensitive.mean())

    log.info("Sensitive heads: %d  Non-sensitive: %d  Cutoff: %.4f", n_sensitive, n_nonsensitive, cutoff)
    log.info("Mean asym sensitive=%.6f  non-sensitive=%.6f  Δμ=%.6f",
             asym_sensitive.mean(), asym_nonsensitive.mean(), dmu)

    u_stat, p_mw = stats.mannwhitneyu(asym_sensitive, asym_nonsensitive, alternative="two-sided")
    log.info("Mann-Whitney U=%.1f  p=%.2e", u_stat, p_mw)

    d = cohen_d(asym_sensitive, asym_nonsensitive)
    log.info("Cohen's d=%.4f", d)

    pearson_r, pearson_p = stats.pearsonr(imp_flat, asym_flat)
    spearman_r, spearman_p = stats.spearmanr(imp_flat, asym_flat)
    log.info("Pearson r=%.4f (p=%.2e)  Spearman ρ=%.4f (p=%.2e)",
             pearson_r, pearson_p, spearman_r, spearman_p)

    # Top 5 most asymmetric sensitive heads
    sens_idx = np.where(sensitive)[0]
    top5_idx = sens_idx[np.argsort(asym_flat[sens_idx])[-5:][::-1]]
    log.info("Top 5 most asymmetric sensitive heads:")
    for rank, idx in enumerate(top5_idx, 1):
        layer, head = divmod(int(idx), H)
        log.info("  Rank %d: layer=%d head=%d asym=%.4f impact=%.4f",
                 rank, layer, head, asym_flat[idx], imp_flat[idx])

    # Per-head CSV
    heads_df = pd.DataFrame({
        "layer":     np.repeat(np.arange(L), H),
        "head":      np.tile(np.arange(H), L),
        "asym_norm": asym_flat,
        "impact":    imp_flat,
        "sensitive": sensitive,
    })
    out_path = PROCESSED_DIR / f"symmetry_analysis_heads_{args.target}.csv"
    heads_df.to_csv(out_path, index=False)
    log.info("Saved: %s", out_path)

    log_result(
        hypothesis=f"H1 — Allosteric-sensitive heads are directionally asymmetric (target: {target_name})",
        script=__file__,
        metrics={
            "Cohen's d (sensitive vs. background)": (d,          "> 0",    d > 0),
            "Δμ (mean asymmetry difference)":        (dmu,        "> 0",    dmu > 0),
            "Mann-Whitney p":                         (p_mw,       "< 0.05", p_mw < 0.05),
            "Spearman ρ (impact vs. asymmetry)":     (spearman_r, "—",      True),
            "Pearson r (impact vs. asymmetry)":      (pearson_r,  "—",      True),
            "N sensitive heads":                      n_sensitive,
            "N non-sensitive heads":                  n_nonsensitive,
            "Mean asym (sensitive)":                  float(asym_sensitive.mean()),
            "Mean asym (non-sensitive)":              float(asym_nonsensitive.mean()),
            target_name:                              str(target_site),
        },
        figures=[
            f"paper/figures/fig_attention_symmetry_{args.target}_v2.png",
            f"paper/figures/fig_attention_asymmetry_map_{args.target}_v2.png",
            f"paper/figures/fig_impact_vs_asymmetry_{args.target}_v2.png",
        ],
        interpretation=(
            f"H1: tests whether ESM-2 heads sensitive to {target_name} ({target_site}) are more "
            "directionally asymmetric than the background 95% of heads. "
            "A significant Cohen's d > 0 with p < 0.05 supports the hypothesis. "
            "The Spearman ρ >> Pearson r pattern indicates a non-linear threshold effect. "
            "Run with --target L for ligand-binding site; --target G for G-protein coupling site. "
            "Compare L and G results: if similar, the asymmetry floor is endpoint-independent "
            "(architectural); H_pathway sign result then becomes the sole endpoint-specific signal."
        ),
        next_steps=(
            f"Run plots/plot_symmetry_analysis.py --target {args.target} to generate figures. "
            "Run both --target L and --target G to compare."
        ),
    )


if __name__ == "__main__":
    main()
