#!/usr/bin/env python3
"""C3 — Sequence-shuffle control.

Generates N_SHUFFLES shuffled A2A sequences (amino-acid composition preserved),
runs ESM-2 on each, and computes the asymmetry Cohen's d for the top-5% heads
by allosteric impact at the fixed target site positions.

Usage:
    python control_shuffle.py --target L   # L_SITE (default)
    python control_shuffle.py --target G   # G_SITE

Output:
    analysis/data/processed/control_shuffle_N1000_{L|G}.csv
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

L_SITE: List[int] = [88, 246, 253]   # T88^3.36, W246^6.48, N253^6.55
G_SITE: List[int] = [102, 224, 288]  # R102^3.50, T224^6.26, Y288^7.53
THRESHOLD: float = 0.3
TOP_FRAC: float = 0.05
N_SHUFFLES: int = 1000
MODEL_NAME: str = "esm2_t33_650M_UR50D"

SCRIPT_DIR = Path(__file__).parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent
PROCESSED_DIR = PROJECT_ROOT / "analysis" / "data" / "processed"
CACHE_PATH = PROCESSED_DIR / "a2a_attention_maps.pt"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


def get_attention_maps(
    sequence: str,
    model: torch.nn.Module,
    alphabet,
    device: str,
) -> torch.Tensor:
    """Return attention maps [L, H, N, N] for *sequence*."""
    batch_converter = alphabet.get_batch_converter()
    _, _, tokens = batch_converter([("protein", sequence)])
    tokens = tokens.to(device)
    with torch.no_grad():
        results = model(tokens, repr_layers=[model.num_layers], return_contacts=True)
    return results["attentions"].squeeze(0).cpu()


def compute_asym_norms(attn: torch.Tensor) -> np.ndarray:
    """Frobenius asymmetry norm per head → [L, H]."""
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
    """Pooled Cohen's d (a − b), matching run_symmetry_analysis.py formula."""
    n_a, n_b = len(a), len(b)
    if n_a < 2 or n_b < 2:
        return float("nan")
    pooled_var = ((n_a - 1) * a.std() ** 2 + (n_b - 1) * b.std() ** 2) / (n_a + n_b - 2)
    pooled_std = float(np.sqrt(pooled_var))
    return float((a.mean() - b.mean()) / pooled_std) if pooled_std > 0 else 0.0


def shuffle_sequence(seq: str, rng: np.random.Generator) -> str:
    arr = np.array(list(seq))
    rng.shuffle(arr)
    return "".join(arr)


def metrics_for_attn(attn: torch.Tensor, target_site: List[int]) -> tuple[float, float, int]:
    """Return (cohen_d, delta_mu, n_sensitive) for *attn* and *target_site*."""
    asym_flat = compute_asym_norms(attn).ravel()
    imp = compute_impacts(attn, target_site)
    cutoff = np.quantile(imp.ravel(), 1.0 - TOP_FRAC)
    sens = imp.ravel() > cutoff
    d = cohen_d(asym_flat[sens], asym_flat[~sens])
    dmu = float(asym_flat[sens].mean() - asym_flat[~sens].mean())
    return d, dmu, int(sens.sum())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", choices=["L", "G"], default="L",
                        help="Site to use as allosteric target (L=L_SITE, G=G_SITE)")
    args = parser.parse_args()
    target_site = L_SITE if args.target == "L" else G_SITE
    target_name = f"{args.target}_SITE"
    out_csv = PROCESSED_DIR / f"control_shuffle_N{N_SHUFFLES}_{args.target}.csv"

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    log.info("Device: %s  Target: %s = %s", device, target_name, target_site)

    from esm import pretrained  # noqa: PLC0415
    model, alphabet = pretrained.load_model_and_alphabet(MODEL_NAME)
    model = model.to(device).eval()

    rows: List[dict] = []
    rng = np.random.default_rng(SEED)

    # Original sequence (use cache if available)
    if CACHE_PATH.exists():
        log.info("Loading cached original A2A attention maps from %s", CACHE_PATH)
        attn_real = torch.load(CACHE_PATH, weights_only=True)
    else:
        log.info("Running ESM-2 on original A2A sequence...")
        attn_real = get_attention_maps(A2A_SEQUENCE, model, alphabet, device)
        torch.save(attn_real, CACHE_PATH)
        log.info("Saved cache → %s", CACHE_PATH)

    d_real, dmu_real, n_sens_real = metrics_for_attn(attn_real, target_site)
    log.info("Original: d=%.4f  Δμ=%.6f  n_sensitive=%d", d_real, dmu_real, n_sens_real)
    rows.append({"shuffle_id": -1, "cohens_d": d_real, "delta_mu": dmu_real,
                 "n_sensitive": n_sens_real, "label": "original"})

    # Shuffled sequences
    for i in range(N_SHUFFLES):
        shuffled_seq = shuffle_sequence(A2A_SEQUENCE, rng)
        log.info("Shuffle %3d / %d: running ESM-2...", i + 1, N_SHUFFLES)
        attn_sh = get_attention_maps(shuffled_seq, model, alphabet, device)
        d_sh, dmu_sh, n_sens_sh = metrics_for_attn(attn_sh, target_site)
        log.info("  d=%.4f  Δμ=%.6f  n_sensitive=%d", d_sh, dmu_sh, n_sens_sh)
        rows.append({"shuffle_id": i, "cohens_d": d_sh, "delta_mu": dmu_sh,
                     "n_sensitive": n_sens_sh, "label": "shuffled"})

    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    log.info("Saved: %s", out_csv)

    null_d = df[df["label"] == "shuffled"]["cohens_d"].values
    p_emp = float((null_d >= d_real).sum()) / len(null_d)
    log.info(
        "Empirical p(d, shuffle): %.4f  (%d / %d shuffles ≥ original d=%.4f)",
        p_emp, int((null_d >= d_real).sum()), N_SHUFFLES, d_real,
    )

    log_result(
        hypothesis=f"H3 — Asymmetry contrast requires evolutionary sequence context (C3: target {target_name})",
        script=__file__,
        metrics={
            "Cohen's d (original)":      (d_real,               "absent in shuffle dist.", p_emp < 0.05),
            "Mean Cohen's d (shuffled)":  (float(null_d.mean()), f"< {d_real:.4f}",         float(null_d.mean()) < d_real),
            "Median Cohen's d (shuffled)":(float(np.median(null_d)), "—",                   True),
            "Empirical p(d, shuffle)":   (p_emp,                "< 0.05",                  p_emp < 0.05),
            "N shuffles":                N_SHUFFLES,
            target_name:                 str(target_site),
        },
        figures=[f"paper/figures/fig_control_shuffle_{args.target}_v1.png"],
        interpretation=(
            f"C3: tests whether the asymmetry contrast at {target_name} requires the real A2A "
            "evolutionary sequence context. Shuffled sequences preserve amino-acid composition "
            "but destroy co-evolutionary constraints. "
            "If real d < shuffled median (as found for L_SITE): evolution partially restrains "
            "asymmetry, encoding a mix of symmetric (MI-like) and asymmetric (TE-like) components. "
            "Compare L and G results: similar patterns confirm the biological suppression effect "
            "is endpoint-independent, further isolating H_pathway sign coherence as the "
            "endpoint-specific signal. See notes/research_design.md §7-8."
        ),
        next_steps=(
            f"Run plots/plot_control_shuffle.py --target {args.target}. "
            "Run both --target L and --target G and compare shuffle distributions."
        ),
    )


if __name__ == "__main__":
    main()
