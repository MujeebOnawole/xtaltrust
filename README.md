# XtalTrust

**Knowing when to trust machine-learned crystal properties.**

XtalTrust is a relational graph convolutional network that predicts properties of
inorganic crystals from their structure, explains each prediction atom by atom, and
attaches a per-prediction trust self-check that needs no ground truth. The two
case-study properties here are formation energy and band gap, but the architecture
and the trust self-check are property-agnostic and apply to any scalar crystal
property across solid-state chemistry, energy materials, catalysis, electronics, and
environmental geochemistry.

The model pairs four chemically-typed bond edges (covalent, polar-covalent, ionic,
metallic) with two ground-truth-free reliability signals, ensemble consensus and
explanation-direction agreement, which sort every prediction into one of four
scenarios (A trustworthy, B overconfident, C underconfident, D unreliable).

## Headline results

- **Accuracy on a compact dataset.** Trained on 7,041 Materials Project structures,
  XtalTrust matches graph networks pre-trained on roughly 19x more data for formation
  energy (MAE 0.073 eV/atom, R² 0.989) and exceeds them for band gap (0.315 eV vs
  0.532 eV).
- **Property-selective edge typing.** Collapsing the four typed edges to one costs
  band gap 0.056 in R² and 14% in RMSE, but leaves formation energy unchanged, so the
  typing is load-bearing for the electronic property and neutral for the extensive one.
- **Bounded trust transfer.** Applied without retraining to 4,015 deduplicated
  JARVIS-DFT structures (a different database and functional), the trust self-check
  transfers for formation energy (Spearman 0.93, enrichment above one) but inverts for
  band gap, where the confident subset is less accurate than the full set.

## Repository layout

```
.
├── src/                      # training and analysis pipeline
│   ├── config.py             # element vocabulary, edge types, search space
│   ├── model.py              # XtalTrust model (RGCNConv + residual + softplus)
│   ├── data_module.py        # data loading, stratified splits, DataLoaders
│   ├── loss.py               # masked MSE with inverse-variance MTL weighting
│   ├── download_data.py      # Materials Project REST query -> id_prop.csv + CIFs
│   ├── build_data.py         # CIF -> PyG graphs (typed edges)
│   ├── hyper.py              # Optuna hyperparameter search
│   ├── stat_val.py           # 3x5 repeated K-fold cross-validation
│   ├── final_eval.py         # top-5 ensemble evaluation on the test set
│   ├── baseline_eval.py      # MEGNet / M3GNet baselines (via MatGL)
│   ├── xai.py                # per-atom occlusion, trust self-check, CIF export
│   ├── edge_ablation.py      # retrain with edges collapsed to one relation
│   ├── edge_ablation_eval.py # compare 4-edge vs 1-edge on the test set
│   ├── external_ood_download.py  # JARVIS-DFT download + vocabulary/stability filter
│   ├── external_ood_dedup.py     # deduplicate the external set against training
│   └── external_ood_eval.py      # external enrichment + Spearman by trust scenario
├── app/                      # Hugging Face Gradio app (inference + XAI + 3D viewer)
├── slurm/                    # HPC submission scripts (main pipeline + ablation + OOD)
├── data/                     # small tabular data + DATA_SOURCES.md (links to MP, JARVIS)
├── results/                  # small result artifacts for the tables and figures
└── README.md
```

## Pipeline

```
src/download_data.py     Materials Project query -> data/id_prop.csv + CIFs
src/build_data.py        CIF -> PyG graphs with 4 typed edges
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

HPC users can run the dependency-chained pipeline via `slurm/run_all.sh`, and the
analysis via `slurm/A1_edge_ablation.sh`, `slurm/B1_ext_dedup.sh`, `slurm/B2_ext_eval.sh`.

## Data

Small tabular files are committed under `data/` and `results/`. Raw structures and
model checkpoints are regenerated from the public sources documented in
[`data/DATA_SOURCES.md`](data/DATA_SOURCES.md) (Materials Project, JARVIS-DFT).

## Web app

The `app/` directory holds the Gradio application deployed on Hugging Face Spaces.
It takes a CIF file and returns ensemble predictions, per-atom XAI attributions, the
trust scenario, and an interactive 3D structure view. To run locally, download the
five checkpoints into `app/models/` and run `python app/app.py`.

## Requirements

- Python 3.10+
- PyTorch, PyTorch Geometric, pymatgen, scikit-learn, Optuna, scipy, pandas, numpy
- App only: gradio, plotly
- Baselines only: matgl
- External OOD only: jarvis-tools

## Citation

```
Onawole, A. T. (2026). XtalTrust: Knowing When to Trust Machine-Learned Crystal Properties.
```

## License

MIT
