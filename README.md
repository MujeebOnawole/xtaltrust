# Mineral RGCN-XAI Predictor

Predict thermodynamic stability and electronic band gap of mineral crystals from CIF files, with per-atom explainable AI (XAI) attributions and interactive 3D visualization.

**Live demo:** [huggingface.co/spaces/catenate/mineral-rgcn-xai](https://huggingface.co/spaces/catenate/mineral-rgcn-xai) (private)

---

## Model

| | |
|---|---|
| **Architecture** | Relational GCN with 4 chemically-typed edges |
| **Training data** | 7,041 minerals from Materials Project (DFT-optimized, VASP/PBE) |
| **Validation** | 3x5 repeated K-fold cross-validation (15 folds) |
| **Ensemble** | Top 5 models selected by validation MAE |
| **Node features** | 100-dim (47-element one-hot + 15 physicochemical + 7 crystal system + padding) |
| **Edge types** | Covalent, Polar Covalent, Ionic, Metallic (classified by Pauling EN difference) |
| **Targets** | Formation energy (eV/atom), Band gap (eV) |
| **Elements** | 47 (H to U, covering >99% of minerals) |

## Performance

| Property | MAE | R² | Test set |
|----------|-----|-----|----------|
| Formation energy | 0.073 eV/atom | 0.989 | 705 minerals |
| Band gap | 0.315 eV | 0.871 | 705 minerals |

## Edge Type Classification

Bonds are classified by Pauling electronegativity difference between atom pairs:

| Edge type | Rule | Example |
|-----------|------|---------|
| **Covalent** | \|Delta EN\| < 0.5 | Si-O in quartz, C-C |
| **Polar Covalent** | 0.5 <= \|Delta EN\| < 1.7 | Fe-S in pyrite, Al-O |
| **Ionic** | \|Delta EN\| >= 1.7 | Na-Cl, Ca-F |
| **Metallic** | Both atoms are metals | Fe-Ni, Cu-Zn |

## XAI: Substructure Masking

For each atom, its node features are zeroed and the prediction change is measured:

```
Attribution(atom_i) = base_prediction - masked_prediction
```

- **Negative attribution** (blue) = stabilizing (lowers formation energy)
- **Positive attribution** (red) = destabilizing (raises formation energy)

All masked graphs are batched into a single forward pass for efficiency.

### Scenario A Trustworthiness Framework

Each prediction is classified by ensemble consensus (CV < 10%) and XAI directional agreement (>=70% of atom attributions match expected direction):

| Scenario | Consensus |Prediction-Explanation Agreement | Interpretation |
|----------|-----------|-----------|----------------|
| **A** | High | Yes | Trustworthy |
| **B** | High | No | Overconfident |
| **C** | Low | Yes | Underconfident |
| **D** | Low | No | Unreliable |

## Application: Acid Mine Drainage Risk

The app contextualizes formation energy predictions for mining geochemistry:

| Formation energy | Stability | AMD risk |
|------------------|-----------|----------|
| < -2.5 eV/atom | Very high (quartz/corundum-like) | Low |
| -2.5 to -1.5 | High (hematite/calcite-like) | Low |
| -1.5 to -0.5 | Moderate | Moderate |
| > -0.5 | Low (pyrite-like) | High |

## Files

| File | Description |
|------|-------------|
| `app.py` | Gradio web interface with mining-industrial UI |
| `model.py` | MineralRGCN architecture (RGCNConv + residual + LayerNorm + softplus) |
| `config.py` | Element vocabulary, edge types, Pauling EN, hyperparameters |
| `build_graph.py` | CIF to PyG graph converter (PBC neighbor search, 4 edge types) |
| `xai_engine.py` | Ensemble prediction, batched substructure masking, 3D plotly visualization |
| `requirements.txt` | Python dependencies |
| `example_cifs/` | 6 reference minerals (Pyrite, Calcite, Hematite, Galena, Halite, Corundum) |
| `models/` | 5 ensemble checkpoints (~5.3 MB each, stored on HuggingFace with Git LFS) |

## Architecture

```
Input CIF
    |
    v
[PBC Neighbor Search (r=8A, k=12)]
    |
    v
[100-dim Node Features]  +  [4 Edge Types by Pauling EN]
    |
    v
[Input Projection: Linear -> ReLU -> Dropout]
    |
    v
[RGCNConv x 4 layers, hidden_dim=256]
    | residual connections + LayerNorm
    v
[Global Mean Pooling]
    |
    v
[MLP Head -> 2 outputs]
    |
    +-- formation_energy_per_atom (unconstrained)
    +-- band_gap (softplus, >= 0)
```

### Best Hyperparameters (Optuna, 25 trials)

| Parameter | Value |
|-----------|-------|
| Hidden dim | 256 |
| Conv layers | 4 |
| Dropout | 0.053 |
| Learning rate | 5.6e-4 |
| Aggregation | mean |

## UI Features

- **Mining-industrial palette**: slate gray, deep navy, safety orange
- **Reduced chemical formulas**: CaCO3 not Ca2C2O6 (pymatgen convention)
- **Quality badge**: green (Scenario A), amber (B), red (C/D)
- **Stability scale**: visual gauge with reference minerals (Pyrite to Corundum)
- **AMD risk badge**: color-coded acid mine drainage risk assessment
- **Band gap interpretation**: metallic, semiconductor, or insulator classification
- **Metal vs. non-metal attribution bar**: shows which sublattice drives the prediction
- **Interactive 3D viewer**: plotly scatter with attribution colorscale and unit cell wireframe
- **Download report**: plain-text summary with predictions, XAI, and model metadata

## Local Development

```bash
pip install -r requirements.txt
python app.py
```

Model checkpoints are not included in this repository (too large for GitHub). They are hosted on HuggingFace Spaces with Git LFS. To run locally, download the 5 `.pt` files from the HuggingFace Space into `models/`.

## Training Pipeline

The full training pipeline (not included here) runs on HPC via SLURM:

```
Step 0: Setup      -> Unzip CIFs
Step 1: Build      -> CIF to PyG graphs (CPU, 4h)
Step 2: Hyper      -> Optuna 25 trials (GPU, 12h)
Step 3: Stat Val   -> 3x5 repeated K-fold CV (GPU, 48h)
Step 4: Final Eval -> Top-5 ensemble on test set (GPU, 2h)
Step 5: XAI        -> Substructure masking + CIF export (GPU, 24h)
```

## Citation

```
Onawole, A. T. (2026). Explainable Relational Graph Convolutional Network for
Predicting Thermodynamic Stability of Mineral Crystal Structures.
```

## License

MIT
