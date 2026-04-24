#!/usr/bin/env python3
"""H_pathway — Allosteric pathway directionality analysis.

For each of the 660 ESM-2 attention heads, compute the signed directionality score:

    δ(l,h) = w_{L→G}(l,h) − w_{G→L}(l,h)

where:
    w_{L→G} = mean attention from L_SITE rows to G_SITE columns
    w_{G→L} = mean attention from G_SITE rows to L_SITE columns

L_SITE: T88^3.36 (toggle partner), W246^6.48 (toggle switch), N253^6.55
G_SITE: R102^3.50 (DRY motif), T224^6.26, Y288^7.53 (NPxxY motif)

A biological allosteric pathway would produce large |δ| with sign-consistent
high-|δ| heads (all predominantly L→G or G→L). Architectural noise produces
small, sign-inconsistent δ.

Does not use impact scoring — not confounded by the C1/C3 architectural floor.
See notes/research_design.md §9 for full design rationale.

Outputs:
    analysis/data/processed/pathway_directionality_heads.csv
    analysis/data/processed/pathway_directionality_null.csv
    analysis/data/processed/pathway_directionality_summary.csv
"""

import logging
import random
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
import torch
from scipy.stats import binomtest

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

# All functionally defined residues — excluded from null-pair sampling
BINDING_POCKET_EXTENDED: List[int] = [85, 89, 168, 169, 264, 274]

TOP_FRAC: float = 0.05
N_NULL_PAIRS: int = 1000
MODEL_NAME: str = "esm2_t33_650M_UR50D"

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
    torch.save(attn, CACHE_PATH)
    log.info("Saved attention maps → %s  shape=%s", CACHE_PATH, tuple(attn.shape))
    return attn


def compute_directionality(
    attn: torch.Tensor,
    site_a: List[int],
    site_b: List[int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute w_{A→B}, w_{B→A}, δ = w_{A→B} − w_{B→A} for all heads.

    site_a, site_b: 1-indexed residue positions.
    Returns three arrays of shape [L, H].
    """
    idx_a = [s - 1 for s in site_a]
    idx_b = [s - 1 for s in site_b]
    A = attn.float()  # [L, H, N, N]

    # A[:, :, idx_a, :]  → [L, H, |a|, N]  (rows = from site_a)
    # [:, :, :, idx_b]   → [L, H, |a|, |b|]  (cols = to site_b)
    w_a_to_b = A[:, :, idx_a, :][:, :, :, idx_b].mean(dim=(-2, -1)).numpy()
    w_b_to_a = A[:, :, idx_b, :][:, :, :, idx_a].mean(dim=(-2, -1)).numpy()
    delta = w_a_to_b - w_b_to_a
    return w_a_to_b, w_b_to_a, delta


def main() -> None:
    attn = load_attention_maps(A2A_SEQUENCE)
    L, H, N, _ = attn.shape
    log.info("Attention maps: L=%d H=%d N=%d", L, H, N)

    # Observed pathway directionality: L_SITE → G_SITE
    w_l_to_g, w_g_to_l, delta = compute_directionality(attn, L_SITE, G_SITE)
    delta_flat = delta.ravel()
    abs_delta_flat = np.abs(delta_flat)

    log.info(
        "Observed: mean|δ|=%.6f  max|δ|=%.6f  mean_δ=%.6f",
        abs_delta_flat.mean(), abs_delta_flat.max(), delta_flat.mean(),
    )

    # Sign consistency among top-k heads by |δ|
    k = max(1, int(round(len(delta_flat) * TOP_FRAC)))  # 33 for 660 heads
    top_k_idx = np.argsort(abs_delta_flat)[-k:]
    top_k_deltas = delta_flat[top_k_idx]
    n_positive = int((top_k_deltas > 0).sum())
    n_negative = int((top_k_deltas < 0).sum())
    majority = max(n_positive, n_negative)
    sign_consistency = majority / k
    dominant_direction = "L→G" if n_positive >= n_negative else "G→L"

    binom_result = binomtest(majority, k, 0.5, alternative="greater")
    binom_p = binom_result.pvalue
    log.info(
        "Top-%d heads: %d L→G, %d G→L  consistency=%.3f  dominant=%s  binomial_p=%.4f",
        k, n_positive, n_negative, sign_consistency, dominant_direction, binom_p,
    )

    # Null model: random matched-size endpoint pairs from non-functional pool
    excluded = set(L_SITE) | set(G_SITE) | set(BINDING_POCKET_EXTENDED)
    valid_pool = [i for i in range(1, len(A2A_SEQUENCE) + 1) if i not in excluded]
    log.info("Null pool: %d / %d residues (excluded %d)", len(valid_pool), len(A2A_SEQUENCE), len(excluded))

    rng = np.random.default_rng(SEED)
    null_rows: List[dict] = []
    n_a, n_b = len(L_SITE), len(G_SITE)

    for it in range(N_NULL_PAIRS):
        null_sites = rng.choice(valid_pool, size=n_a + n_b, replace=False).tolist()
        null_a, null_b = null_sites[:n_a], null_sites[n_a:]
        _, _, delta_null = compute_directionality(attn, null_a, null_b)
        null_rows.append({
            "iteration":      it,
            "mean_abs_delta": float(np.abs(delta_null).mean()),
            "sites_a":        str(null_a),
            "sites_b":        str(null_b),
        })
        if (it + 1) % 200 == 0:
            log.info("  %4d / %d null pairs done", it + 1, N_NULL_PAIRS)

    null_df = pd.DataFrame(null_rows)
    null_path = PROCESSED_DIR / "pathway_directionality_null.csv"
    null_df.to_csv(null_path, index=False)
    log.info("Saved null: %s", null_path)

    null_mean_abs = null_df["mean_abs_delta"].values
    obs_mean_abs = float(abs_delta_flat.mean())
    p_emp = float((null_mean_abs >= obs_mean_abs).sum()) / len(null_mean_abs)

    log.info(
        "Empirical p(mean|δ|): %.4f  (observed=%.6f  null=%.6f ± %.6f)",
        p_emp, obs_mean_abs, null_mean_abs.mean(), null_mean_abs.std(),
    )

    # Per-head output
    heads_df = pd.DataFrame({
        "layer":      np.repeat(np.arange(L), H),
        "head":       np.tile(np.arange(H), L),
        "w_L_to_G":   w_l_to_g.ravel(),
        "w_G_to_L":   w_g_to_l.ravel(),
        "delta":      delta_flat,
        "abs_delta":  abs_delta_flat,
        "in_top_k":   np.isin(np.arange(L * H), top_k_idx),
    })
    heads_path = PROCESSED_DIR / "pathway_directionality_heads.csv"
    heads_df.to_csv(heads_path, index=False)
    log.info("Saved heads: %s", heads_path)

    # Summary table
    summary = pd.DataFrame([
        {"metric": "obs_mean_abs_delta",      "value": obs_mean_abs},
        {"metric": "null_mean_abs_delta",     "value": float(null_mean_abs.mean())},
        {"metric": "null_std_abs_delta",      "value": float(null_mean_abs.std())},
        {"metric": "empirical_p",             "value": p_emp},
        {"metric": "sign_consistency_top_k",  "value": sign_consistency},
        {"metric": "binomial_p",              "value": binom_p},
        {"metric": "dominant_direction",      "value": dominant_direction},
        {"metric": "k",                       "value": k},
        {"metric": "n_positive_top_k",        "value": n_positive},
        {"metric": "n_negative_top_k",        "value": n_negative},
        {"metric": "L_SITE",                  "value": str(L_SITE)},
        {"metric": "G_SITE",                  "value": str(G_SITE)},
    ])
    summary_path = PROCESSED_DIR / "pathway_directionality_summary.csv"
    summary.to_csv(summary_path, index=False)
    log.info("Saved summary: %s", summary_path)

    log_result(
        hypothesis="H_pathway — ESM-2 heads encode directional attention along the allosteric channel",
        script=__file__,
        metrics={
            "Observed mean |δ|(L,G)":    (obs_mean_abs,              "upper tail of null (p < 0.05)", p_emp < 0.05),
            "Empirical p(mean |δ|)":     (p_emp,                     "< 0.05",                        p_emp < 0.05),
            "Sign consistency (top-k)":  (sign_consistency,           "> 0.7",                         sign_consistency > 0.7),
            "Binomial p (sign, top-k)":  (binom_p,                   "< 0.05",                        binom_p < 0.05),
            "Dominant direction":         dominant_direction,
            "Null mean |δ|":             (float(null_mean_abs.mean()), "—",                             True),
            "Null std |δ|":              (float(null_mean_abs.std()),  "—",                             True),
            "N null pairs":               N_NULL_PAIRS,
            "k (top 5%)":                 k,
            "N positive top-k":           n_positive,
            "N negative top-k":           n_negative,
        },
        figures=[
            "paper/figures/fig_pathway_delta_dist_v1.png",
            "paper/figures/fig_pathway_top_heads_v1.png",
        ],
        interpretation=(
            "H_pathway: tests whether ESM-2 attention heads show directional information flow "
            "between the ligand-binding site (L_SITE: T88, W246, N253 — toggle switch + conserved "
            "activation) and the G-protein coupling interface (G_SITE: R102 DRY, T224, Y288 NPxxY). "
            "δ = w_{L→G} − w_{G→L} measures the net directionality for each head. A significant "
            "empirical p (obs. mean |δ| in upper tail of 1000 random matched-size endpoint pairs) "
            "indicates L↔G asymmetry is not arbitrary. Sign consistency of top-k heads tests whether "
            "the direction of flow is biologically coherent rather than random. "
            "This design avoids the impact-score architectural confound from C1/C3 (no impact scoring "
            "used — directionality is measured directly). See notes/research_design.md §9."
        ),
        next_steps=(
            "If positive: run analysis/scripts/plots/plot_pathway_directionality.py. "
            "Identify top-k head (layer, head) identities. Compare overlap with original 33 "
            "allosteric-sensitive heads. Draft Results §3 and update notes/hypotheses.md H_pathway. "
            "If negative: see notes/research_design.md §9 for reassessment options."
        ),
    )


if __name__ == "__main__":
    main()
