#!/usr/bin/env python3
"""C1 — Random-site null model.

For N_ITER iterations, sample N_RANDOM_SITES residues uniformly from the
non-functional pool (excluding L_SITE, G_SITE, and BINDING_POCKET_EXTENDED).
Recompute Allo-Allo impact for every head using the sampled set as the target.
Record Cohen's d and Δμ of the asymmetry norms for the resulting top-5% heads
vs. background.

Compare against the observed values from the target site to yield an empirical p-value.

Usage:
    python null_random_sites.py --target L   # L_SITE (default)
    python null_random_sites.py --target G   # G_SITE

Output:
    analysis/data/processed/null_random_sites_N10000_{L|G}.csv
"""

import argparse
import logging
import random
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
import torch

from utils import log_result

SEED = 20260424
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

A2A_SEQUENCE = (
    "MPIMGSSVYITVELAIAVLAILGNVLVCWAVWLNSNLQNVTNYFVVSLAAADIAVGVLAIPFAIT"
    "ISTGFCAACHGCLFIACFVLVLTQSSIFSLLAIAIDRYIAIRIPLRYNGLVTGTRAKGIIAICWVL"
    "SFAIGLTPMLGWNNCGQPKEGKQHSQGCGEGQVACLFEDVVPMNYMVYFNFFACVLVPLLLMLGVY"
    "LRIFLAARRQLKQMESQPLPGERARSTLQKEVHAAKSLAIIVGLFALCWLPLHIINCFTFFCPDCSH"
    "APLWLMYLAIVLSHTNSVVNPFIYAYRIREFRQTFRKIIRSHVLRQQEPFKA"
)

L_SITE: List[int] = [88, 246, 253]   # 1-indexed: T88^3.36, W246^6.48, N253^6.55
G_SITE: List[int] = [102, 224, 288]  # 1-indexed: R102^3.50, T224^6.26, Y288^7.53
BINDING_POCKET_EXTENDED: List[int] = [85, 89, 168, 169, 264, 274]
THRESHOLD: float = 0.3
TOP_FRAC: float = 0.05
N_RANDOM_SITES: int = 3
N_ITER: int = 10000
MODEL_NAME: str = "esm2_t33_650M_UR50D"

SCRIPT_DIR = Path(__file__).parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent
PROCESSED_DIR = PROJECT_ROOT / "analysis" / "data" / "processed"
CACHE_PATH = PROCESSED_DIR / "a2a_attention_maps.pt"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


def load_attention_maps(sequence: str) -> torch.Tensor:
    """Return attention maps [L, H, N, N] for *sequence*, using on-disk cache if present."""
    if CACHE_PATH.exists():
        log.info("Loading cached attention maps from %s", CACHE_PATH)
        return torch.load(CACHE_PATH, weights_only=True)

    log.info("Running ESM-2 inference for A2A (%d aa) — this takes ~30 s on MPS...", len(sequence))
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

    attn = results["attentions"].squeeze(0).cpu()  # [L, H, N, N]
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

    mask = attn > threshold                         # [L, H, N, N]
    w_total = mask.sum(dim=(-2, -1)).float()        # [L, H]

    w_allo = torch.zeros(L, H)
    for s in sites_0indexed:
        col_attn = attn[:, :, :, s]                 # [L, H, N]
        col_mask = mask[:, :, :, s]                 # [L, H, N]
        w_allo += (col_attn * col_mask).sum(dim=-1)

    impacts = torch.where(
        w_total > 0,
        (w_allo / w_total) * length_factor,
        torch.zeros_like(w_total),
    )
    return impacts.numpy()


def cohen_d(a: np.ndarray, b: np.ndarray) -> float:
    """Pooled Cohen's d (a − b), matching run_symmetry_analysis.py formula."""
    n_a, n_b = len(a), len(b)
    if n_a < 2 or n_b < 2:
        return float("nan")
    pooled_var = ((n_a - 1) * a.std() ** 2 + (n_b - 1) * b.std() ** 2) / (n_a + n_b - 2)
    pooled_std = float(np.sqrt(pooled_var))
    return float((a.mean() - b.mean()) / pooled_std) if pooled_std > 0 else 0.0


def top_frac_mask(impacts: np.ndarray, frac: float = TOP_FRAC) -> np.ndarray:
    """Boolean mask over flattened impacts for the top *frac* fraction."""
    cutoff = np.quantile(impacts.ravel(), 1.0 - frac)
    return impacts.ravel() > cutoff


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", choices=["L", "G"], default="L",
                        help="Site to use as allosteric target (L=L_SITE, G=G_SITE)")
    args = parser.parse_args()
    target_site = L_SITE if args.target == "L" else G_SITE
    target_name = f"{args.target}_SITE"
    out_csv = PROCESSED_DIR / f"null_random_sites_N{N_ITER}_{args.target}.csv"

    attn = load_attention_maps(A2A_SEQUENCE)
    L, H, N, _ = attn.shape
    log.info("Attention maps: L=%d H=%d N=%d", L, H, N)
    log.info("Target: %s = %s", target_name, target_site)

    asym_flat = compute_asym_norms(attn).ravel()   # [L*H]

    # Observed values (target_site)
    imp_obs = compute_impacts(attn, target_site)
    sens_obs = top_frac_mask(imp_obs)
    d_obs = cohen_d(asym_flat[sens_obs], asym_flat[~sens_obs])
    dmu_obs = float(asym_flat[sens_obs].mean() - asym_flat[~sens_obs].mean())
    log.info("Observed: d=%.4f  Δμ=%.6f  n_sensitive=%d", d_obs, dmu_obs, sens_obs.sum())

    # Build null-sampling pool: exclude all functionally defined residues
    excluded = set(L_SITE) | set(G_SITE) | set(BINDING_POCKET_EXTENDED)
    valid_pool = [i for i in range(1, len(A2A_SEQUENCE) + 1) if i not in excluded]
    log.info("Null-sampling pool: %d / %d residues (excluded %d)", len(valid_pool), len(A2A_SEQUENCE), len(excluded))

    rng = np.random.default_rng(SEED)
    rows: List[dict] = []

    for it in range(N_ITER):
        sampled = rng.choice(valid_pool, size=N_RANDOM_SITES, replace=False).tolist()
        imp_null = compute_impacts(attn, sampled)
        sens_null = top_frac_mask(imp_null)
        d_null = cohen_d(asym_flat[sens_null], asym_flat[~sens_null])
        dmu_null = float(asym_flat[sens_null].mean() - asym_flat[~sens_null].mean())
        rows.append({"iteration": it, "cohens_d": d_null, "delta_mu": dmu_null,
                     "sites": str(sampled), "label": "null"})
        if (it + 1) % 200 == 0:
            log.info("  %4d / %d iterations done", it + 1, N_ITER)

    rows.append({"iteration": -1, "cohens_d": d_obs, "delta_mu": dmu_obs,
                 "sites": str(target_site), "label": "observed"})

    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    log.info("Saved: %s", out_csv)

    null_d = df[df["label"] == "null"]["cohens_d"].values
    null_dmu = df[df["label"] == "null"]["delta_mu"].values
    p_emp_d = float((null_d >= d_obs).sum()) / len(null_d)
    p_emp_dmu = float((null_dmu >= dmu_obs).sum()) / len(null_dmu)
    log.info("Empirical p(d):   %.4f  (%d / %d null ≥ observed)",
             p_emp_d, int((null_d >= d_obs).sum()), N_ITER)
    log.info("Empirical p(Δμ):  %.4f  (%d / %d null ≥ observed)",
             p_emp_dmu, int((null_dmu >= dmu_obs).sum()), N_ITER)

    log_result(
        hypothesis=f"H2 — Asymmetry contrast not a property of arbitrary residue sets (C1: target {target_name})",
        script=__file__,
        metrics={
            "Observed Cohen's d":      (d_obs,     "upper tail of null (p < 0.05)", p_emp_d < 0.05),
            "Observed Δμ":             (dmu_obs,   "upper tail of null (p < 0.05)", p_emp_dmu < 0.05),
            "Empirical p(d)":          (p_emp_d,   "< 0.05",                        p_emp_d < 0.05),
            "Empirical p(Δμ)":         (p_emp_dmu, "< 0.05",                        p_emp_dmu < 0.05),
            "N null iterations":       N_ITER,
            target_name:               str(target_site),
        },
        figures=[f"paper/figures/fig_null_random_{args.target}_v1.png"],
        interpretation=(
            f"C1: tests whether the impact-score asymmetry contrast is specific to {target_name} or "
            "arises for any 3-residue selection. The null distribution is built from 10,000 random "
            "3-residue sets (excluding all functionally defined residues). "
            "Compare L and G results: if both yield similar p-values and null distributions, "
            "the architectural floor is symmetric across endpoints — making H_pathway sign "
            "coherence the sole endpoint-specific signal. See notes/research_design.md §7-8."
        ),
        next_steps=(
            f"Run plots/plot_null_random_sites.py --target {args.target}. "
            "Run both --target L and --target G and compare null distributions."
        ),
    )


if __name__ == "__main__":
    main()
