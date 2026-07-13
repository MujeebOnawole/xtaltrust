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

## Model checkpoints

Five ensemble checkpoints (~5.3 MB each) are hosted on the Hugging Face Space,
not in this repository. Download the `.pt` files into `app/models/` to run the
app locally, or regenerate them with the training pipeline (`slurm/run_all.sh`).
