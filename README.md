# allosteric-asymmetry

Analysis code and pre-computed results for:

**Directional allosteric communication encoded in protein language model attention**

*Aurelio Moya-Garcia — Universidad de Málaga*

Preprint: *to be added upon bioRxiv submission*

---

## Overview

We ask whether ESM-2 (a protein language model trained on sequences alone) encodes directional allosteric communication in its attention heads, without any structural or dynamics supervision.

The analysis focuses on the adenosine A2A receptor (A2AR, UniProt P29274), a class A GPCR with well-characterised allosteric coupling between the ligand-binding site (L_SITE: T88, W246, N253) and the G-protein interface (G_SITE: R102, T224, Y288).

Main finding: attention heads sensitive to allosteric sites show significant directional asymmetry (L→G bias, 31/33 top heads, binomial p = 6.5 × 10⁻⁸), consistent with the known direction of allosteric signal propagation.

---

## Repository layout

```
analysis/
  scripts/          analysis scripts (data pipeline)
  scripts/plots/    visualisation scripts (figures only)
  data/processed/   pre-computed CSV results
paper/
  figures/          publication figures (PNG)
```

---

## Dependencies

Python 3.11. Tested on macOS (Apple Silicon, MPS device).

```bash
pip install -r requirements.txt
```

ESM-2 model weights (~1.3 GB) are downloaded automatically by `fair-esm` on first run.

---

## Reproducing the analysis

Run all scripts from the `analysis/scripts/` directory (so that `utils` and `allo_analyzer` are importable by name).

### Step 1 — Symmetry analysis

```bash
python run_symmetry_analysis.py --target L   # L_SITE
python run_symmetry_analysis.py --target G   # G_SITE
```

The first run extracts attention maps from ESM-2 and caches them to
`analysis/data/processed/a2a_attention_maps.pt` (255 MB). Subsequent scripts reuse this cache.

### Step 2 — Null controls

```bash
python null_random_sites.py --target L --n_permutations 10000   # C1, L_SITE
python null_random_sites.py --target G --n_permutations 10000   # C1, G_SITE
python control_shuffle.py   --target L --n_permutations 1000    # C3, L_SITE
python control_shuffle.py   --target G --n_permutations 1000    # C3, G_SITE
```

### Step 3 — Pathway directionality

```bash
python pathway_directionality.py
python pathway_columnsink_cleanup.py
```

### Step 4 — Figures

```bash
python plots/plot_symmetry_analysis.py  --target L
python plots/plot_symmetry_analysis.py  --target G
python plots/plot_null_random_sites.py  --target L
python plots/plot_null_random_sites.py  --target G
python plots/plot_control_shuffle.py    --target L
python plots/plot_control_shuffle.py    --target G
python plots/plot_layer_sign.py
python plots/plot_pathway_sign.py
python plots/plot_three_component.py
python plots/plot_columnsink_robustness.py
```

Figures are written to `paper/figures/`.

---

## Pre-computed results

`analysis/data/processed/` contains the CSV outputs from each step. The 255 MB
attention-map cache (`a2a_attention_maps.pt`) is not tracked; regenerate it by
running Step 1.

---

## Citation

*To be added upon bioRxiv submission.*

---

## License

MIT
