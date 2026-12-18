# XtalTrust

Code, data and results for **"Identifying Reliable Predictions in High-Throughput Crystal Screening Using Bond-Aware Graph Networks"**.

A bond-aware relational graph convolutional network predicts properties of inorganic
crystals from their structure, explains each prediction atom by atom, and attaches a
per-prediction reliability label that needs no ground truth. The case-study properties are
formation energy and band gap, and the architecture and trust framework apply to any scalar
crystal property.

Every bond is classified from its Pauling electronegativity difference as covalent,
covalent-polar, ionic or metallic, and the network learns separate message-passing weights
for each. Two signals, ensemble consensus and explanation agreement, sort every prediction
into one of four scenarios (A trustworthy, B overconfident, C underconfident, D unreliable),
so a DFT group can accept reliable predictions and send the rest for calculation.

## Headline results

- **Accuracy on a compact dataset.** Trained on 7,041 Materials Project structures, the model
  matches graph networks pre-trained on eight to ten times more data for formation energy
  (MAE 0.073 eV/atom, R² 0.989) and exceeds them for band gap (0.315 eV vs 0.532 eV).
- **Accuracy does not depend on separating the bond types.** A one-bond-type ensemble retrained
  on the same split reaches a band-gap MAE of 0.287 eV and a formation-energy MAE of 0.060 eV/atom
  (four bond types: 0.315 eV and 0.073 eV/atom). The four-type ensemble is the model carried
  through the trust analysis.
- **The bond-type definition changes the explanations.** Per-atom occlusion attributions of a
  one-type member correlate with those of a four-type member at a median Pearson r of 0.81
  (formation energy) and 0.79 (band gap), against 0.98 and 0.94 among four-type members. Oxygen
  and fluorine lower the formation energy by -0.048 and -0.081 eV/atom with four bond types and
  by -0.018 and -0.043 eV/atom with one.
- **Trust transfers across databases.** Applied without retraining to 4,015 deduplicated
  JARVIS-DFT structures computed with a different functional, formation energy is ranked with a
  Spearman correlation of 0.93, and the band-gap predictions labelled Scenario A have a mean
  absolute error of 0.04 eV against 0.74 eV for the full set. Consensus is expressed on the
  scale of the property: an ensemble standard deviation below 0.05 in its units (eV/atom for
  formation energy, eV for band gap).

## Repository layout

```
.
├── src/                      # training and analysis pipeline
│   ├── config.py             # element vocabulary, edge types, search space
│   ├── model.py              # XtalTrust model (RGCNConv + residual + softplus)
│   ├── data_module.py        # data loading, stratified splits, DataLoaders
│   ├── loss.py               # masked MSE with inverse-variance MTL weighting
│   ├── download_data.py      # Materials Project REST query -> id_prop.csv + CIFs
│   ├── build_data.py         # CIF -> PyG graphs (bond-aware edges)
│   ├── hyper.py              # Optuna hyperparameter search
│   ├── stat_val.py           # 3x5 repeated K-fold cross-validation
│   ├── final_eval.py         # top-5 ensemble evaluation on the test set
│   ├── baseline_eval.py      # MEGNet / M3GNet baselines (via MatGL)
│   ├── xai.py                # per-atom occlusion, trust self-check, CIF export
│   ├── trust_numbers.py      # trust scenarios and Tables 6 and 7 from the saved outputs
│   ├── edge_ablation.py      # retrain with edges collapsed to one relation
│   ├── edge_ablation_eval.py # compare 4-edge vs 1-edge on the test set
│   ├── external_ood_download.py  # JARVIS-DFT download + vocabulary/stability filter
│   ├── external_ood_dedup.py     # deduplicate the external set against training
│   └── external_ood_eval.py      # external enrichment + Spearman by trust scenario
├── data/                     # small tabular data, split_assignment.csv, DATA_SOURCES.md
├── checkpoints/              # the five selected-ensemble checkpoints + best_models.json
├── results/                  # result artifacts for the tables and figures (see Provenance)
└── README.md
```

## Pipeline

```
src/download_data.py     Materials Project query -> data/id_prop.csv + CIFs
src/build_data.py        CIF -> PyG graphs with 4 bond-type edges
src/hyper.py             Optuna 25-trial hyperparameter search
src/stat_val.py          3x5 repeated K-fold CV (15 folds), save checkpoints
src/final_eval.py        top-5 ensemble on the held-out test set
src/xai.py               per-atom attributions + trust self-check
src/baseline_eval.py     MEGNet / M3GNet comparison on the same test set
```

Analysis (imports the same pipeline modules directly, no path hacks):

```
src/edge_ablation.py + src/edge_ablation_eval.py    edge-typing ablation
src/external_ood_download.py + _dedup.py + _eval.py  external OOD trust test
```

Each script is a standalone entry point and is run with `python src/<script>.py`
(see each file's argument parser for options).

## Data

Small tabular files are committed under `data/` and `results/`. Raw structures are
regenerated from the public sources documented in
[`data/DATA_SOURCES.md`](data/DATA_SOURCES.md) (Materials Project, JARVIS-DFT).

### Data split

Training (80%, 5,632 crystals), validation (10%, 704) and test (10%, 705), stratified by crystal
system. `src/build_data.py` makes the split (two-stage `train_test_split`, `random_state=42`), and
`data/split_assignment.csv` lists it per crystal (`material_id`, `group`). Cross-validation
(3 repeats x 5 folds) runs over the training and validation crystals only, and the test set is used
once for the reported results.

### Checkpoints

`checkpoints/` holds the five-member selected ensemble used for every reported result. The members are the five of the 15 cross-validation models (the all-model set) with the
lowest validation formation-energy MAE. `checkpoints/best_models.json` lists each file with its MD5,
repeat, fold and validation MAE, together with the test results of the selected ensemble.

### Provenance

| Result | File that produced it |
|---|---|
| Test predictions and metrics (705 crystals) | `results/test_predictions.csv`, `results/ensemble_summary.json` (`src/final_eval.py`) |
| Trust scenarios, Tables 6 and 7 | `src/trust_numbers.py` writes `results/tables/numbers.json` |
| Attribution outputs | `results/xai_results/` (`src/xai.py`); the `scenario` column there records explanation agreement |
| External set (4,015 JARVIS-DFT structures) | `results/external_ood/ext_predictions.csv`, `data/ext_ood/` |
| Attribution comparison, Tables S9 and S10 | `results/bond_type_attributions/` (occlusion of `src/xai.py` applied to the selected one-type member; `summary.md`) |
| One-bond-type comparison, Table 5 and Figure 3 | `results/ablation_comparison.json`, `results/ablation_one_bond_type/` |

Values in this repository are recomputed from the released checkpoints and data files, and the
table lists the file that produced each number. Where a value differs slightly from the printed
paper, this repository is the reference version.

## Requirements

- Python 3.10+
- PyTorch, PyTorch Geometric, pymatgen, scikit-learn, Optuna, scipy, pandas, numpy
- Baselines only: matgl
- External OOD only: jarvis-tools

## Citation

```
Onawole, A. T., Odebowale, A. A., Bolarinwa, S. O., Ogunlakin, N., and Sulaiman, K. O. (2026). Identifying Reliable Predictions in High-Throughput Crystal Screening Using Bond-Aware Graph Networks.
```

## License

MIT
