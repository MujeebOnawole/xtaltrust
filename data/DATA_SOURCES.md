# Data sources

Large data (CIF archives, processed graph tensors, model checkpoints) are not
committed to this repository. The small tabular files that are committed are
enough to reproduce the tables and figures; the raw structures are regenerated
from the public sources below.

## Committed here

| File | What it is |
|------|-----------|
| `data/id_prop.csv` | 7,041 training structures: material_id, formula, formation energy (eV/atom), band gap (eV), crystal system |
| `data/property_stats.json` | Per-property mean, std, min, max used for loss weighting and XAI direction |
| `data/ext_ood/ext_id_prop.csv` | JARVIS-DFT external structures kept after the vocabulary and stability filter |
| `data/ext_ood/ext_disjoint.csv` | The 4,015 external structures that survive deduplication against the training set |
| `data/ext_ood/dedup_report.json` | Deduplication counts (duplicates removed, novel composition, novel polymorph) |
| `results/` | Small result artifacts: CV summary, ensemble metrics, test predictions, baseline comparison, edge-ablation comparison, external-OOD enrichment, per-element XAI summaries |

## Training data (regenerate with `src/download_data.py`)

- **Materials Project** — https://materialsproject.org (REST API v2: https://api.materialsproject.org).
  Query: `energy_above_hull <= 0.1 eV/atom`, `2 <= nsites <= 200`, `2 <= nelements <= 6`,
  restricted to the 51-element vocabulary in `src/config.py`. DFT-relaxed, PBE functional.
  An API key is required (free): https://next-gen.materialsproject.org/api
- Reference: Jain et al. (2013), *APL Materials* 1(1), 011002.

## External out-of-distribution data (regenerate with `src/external_ood_download.py`)

- **JARVIS-DFT** (`dft_3d`) — https://jarvis.nist.gov/ ; loaded through the
  `jarvis-tools` package (`from jarvis.db.figshare import data; data("dft_3d")`).
  Fields used: `formation_energy_peratom`, `optb88vdw_bandgap`, `ehull`, `crys`.
  Same vocabulary and stability filter as training. Computed with the OptB88vdW
  functional, which differs from the Materials Project PBE reference and creates
  a genuine cross-functional distribution shift.
- Reference: Choudhary et al. (2020), *npj Computational Materials* 6, 173.

## The 705-structure test set

The test set is the 10% held-out split of the 7,041 training structures
(stratified by crystal system, seed 42). Its material_ids and formulas are the
`material_id` and `formula` columns of `results/xai_results/xai_band_gap.csv` and
`results/xai_results/xai_formation_energy_per_atom.csv` (705 rows each), and the
per-structure true-vs-predicted values are in `results/test_predictions.csv`. A
reader can pull the same 705 structures from the Materials Project by material_id
and reproduce every number in the comparison.

## Baseline models (the "more with less" comparison)

XtalTrust is trained on **7,041** structures. The baselines below are pre-trained
on the **full Materials Project (~130,000 structures, roughly 19x more data)** and
are evaluated on the identical 705-structure test set by `src/baseline_eval.py`, so
the comparison isolates data efficiency rather than test-set choice. Results are in
`results/baseline_comparison.json`.

All three baselines load through MatGL (no retraining), using these exact
pre-trained model identifiers:

| Baseline | Property | MatGL model id |
|----------|----------|----------------|
| MEGNet | Formation energy | `MEGNet-MP-2018.6.1-Eform` |
| MEGNet | Band gap (multi-fidelity, PBE) | `MEGNet-MP-2019.4.1-BandGap-mfi` |
| M3GNet | Formation energy | `M3GNet-MP-2018.6.1-Eform` |

```python
import matgl
model = matgl.load_model("MEGNet-MP-2018.6.1-Eform")   # downloads on first use
```

- **MatGL** (loader and pre-trained weights) — https://github.com/materialsvirtuallab/matgl ;
  the pre-trained models are in the MatGL registry under `pretrained_models/`.
- **MEGNet** — Chen et al. (2019), *Chemistry of Materials* 31(9), 3564-3572.
- **M3GNet** — Chen and Ong (2022), *Nature Computational Science* 2(11), 718-728.

The MEGNet/M3GNet formation-energy weights (`MP-2018.6.1`) and the MEGNet
band-gap weights (`MP-2019.4.1`) were fit on Materials Project snapshots of roughly
130,000 structures. Running `src/baseline_eval.py` against the committed 705-row
test set reproduces `results/baseline_comparison.json`.

## Model checkpoints

Model checkpoints are not committed to this repository. Regenerate them with the
training pipeline in `src/` (`hyper.py`, then `stat_val.py`), which writes the five-model
ensemble into `results/`, and copy the `.pt` files into `app/models/` to run the app locally.
