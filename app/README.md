---
title: XtalTrust Crystal Property XAI Predictor
emoji: "\U0001F52C"
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 5.25.2
app_file: app.py
pinned: false
---

# XtalTrust: Crystal Property & XAI Predictor

Predict formation energy and electronic band gap of any inorganic crystal from a CIF file, with per-atom explainable AI (XAI) attributions, a per-prediction trust self-check, and interactive 3D visualization.

The architecture and the trust self-check are property-agnostic. Formation energy and band gap are the two case-study properties shown here, but the same approach extends to other crystal properties across solid-state chemistry, energy materials (battery electrodes, solid electrolytes), catalysis, electronics, and environmental geochemistry.

**Live demo:** [huggingface.co/spaces/catenate/mineral-rgcn-xai](https://huggingface.co/spaces/catenate/mineral-rgcn-xai) (private)

---

## Model

| | |
|---|---|
| **Architecture** | Relational GCN with 4 chemically-typed edges |
| **Training data** | 7,041 crystal structures from Materials Project (DFT-optimized, VASP/PBE) |
| **Validation** | 3x5 repeated K-fold cross-validation (15 folds) |
| **Ensemble** | Top 5 models selected by validation MAE |
| **Node features** | 100-dim (51-element one-hot + 14 physicochemical + 7 crystal system + padding) |
| **Edge types** | Covalent, Polar Covalent, Ionic, Metallic (classified by Pauling EN difference) |
| **Targets** | Formation energy (eV/atom), Band gap (eV) |
| **Elements** | 51 (H to U) |

## Performance

| Property | MAE | R² | Test set |
|----------|-----|-----|----------|
| Formation energy | 0.073 eV/atom | 0.989 | 705 structures |
| Band gap | 0.315 eV | 0.871 | 705 structures |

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

- **Negative attribution** (blue) = lowers the predicted property
- **Positive attribution** (red) = raises the predicted property

All masked graphs are batched into a single forward pass for efficiency.

### Trust Self-Check (Scenario A to D)

Each prediction is classified by ensemble consensus (CV < 10%) and XAI directional agreement (>=70% of atom attributions match the expected direction):

| Scenario | Consensus | Agreement | Interpretation |
|----------|-----------|-----------|----------------|
| **A** | High | Yes | Trustworthy |
| **B** | High | No | Overconfident |
| **C** | Low | Yes | Underconfident |
| **D** | Low | No | Unreliable |

The self-check needs no ground truth and is computed at inference time, so it flags predictions to validate before acting on them.

## Thermodynamic Stability Readout

Formation energy is summarised as a domain-neutral stability tier, relative to the training-set distribution:

| Formation energy | Stability tier |
|------------------|----------------|
| < -2.5 eV/atom | Very high |
| -2.5 to -1.5 | High |
| -1.5 to -0.5 | Moderate |
| > -0.5 | Low |

## Files

| File | Description |
|------|-------------|
| `app.py` | Gradio web interface |
| `model.py` | RGCN architecture (RGCNConv + residual + LayerNorm + softplus) |
| `config.py` | Element vocabulary, edge types, Pauling EN, hyperparameters |
| `build_graph.py` | CIF to PyG graph converter (PBC neighbor search, 4 edge types) |
| `xai_engine.py` | Ensemble prediction, batched substructure masking, 3D plotly visualization |
| `requirements.txt` | Python dependencies |
| `example_cifs/` | 6 reference crystals (Pyrite, Calcite, Hematite, Galena, Halite, Corundum) |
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

- **Quality badge**: green (Scenario A), amber (B), red (C/D)
- **Stability scale**: visual gauge with reference crystals (Pyrite to Corundum)
- **Stability tier**: color-coded thermodynamic-stability readout from formation energy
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

## Citation

```
Onawole, A. T. (2026). XtalTrust: Knowing When to Trust Machine-Learned Crystal Properties.
```

## License

MIT
