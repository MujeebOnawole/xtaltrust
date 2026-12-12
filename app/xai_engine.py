"""
xai_engine.py - Ensemble prediction, XAI attribution, and 3D visualization

Loads top-5 model ensemble, runs substructure masking, generates interactive
plotly 3D crystal structures colored by attribution.
"""

import os
import glob
import numpy as np
import torch
from torch_geometric.data import Batch
from collections import defaultdict

from config import (
    BEST_HYPERPARAMETERS, MODEL_DIR, NUM_EDGE_TYPES,
    PROPERTY_NAMES, PROPERTY_LABELS, PROPERTY_UNITS, PROPERTY_MEANS,
    METALS, EDGE_TYPES,
)
from model import create_model


# =============================================================================
# MODEL LOADING
# =============================================================================

_CACHED_MODELS = None
_CACHED_BEST = None


def load_ensemble(device='cpu'):
    """Load top-5 ensemble models (cached after first call)."""
    global _CACHED_MODELS, _CACHED_BEST

    if _CACHED_MODELS is not None:
        return _CACHED_MODELS, _CACHED_BEST

    hp = BEST_HYPERPARAMETERS
    ckpt_files = sorted(glob.glob(os.path.join(MODEL_DIR, '*.pt')))
    if not ckpt_files:
        raise FileNotFoundError(f"No model checkpoints found in {MODEL_DIR}")

    # Sort by val_mae, take top 5
    checkpoints = []
    for f in ckpt_files:
        ckpt = torch.load(f, map_location='cpu', weights_only=False)
        checkpoints.append((f, ckpt.get('val_mae', float('inf')), ckpt))
    checkpoints.sort(key=lambda x: x[1])
    top = checkpoints[:5]

    models = []
    for f, mae, ckpt in top:
        model = create_model(
            node_feature_dim=hp['node_feature_dim'],
            hidden_dim=hp['hidden_dim'],
            num_conv_layers=hp['num_conv_layers'],
            num_edge_types=NUM_EDGE_TYPES,
            dropout=0.0,
            property_names=PROPERTY_NAMES,
        )
        model.load_state_dict(ckpt['model_state_dict'])
        model.to(device)
        model.eval()
        models.append(model)

    _CACHED_MODELS = models
    _CACHED_BEST = models[0]
    return models, models[0]


# =============================================================================
# ENSEMBLE PREDICTION
# =============================================================================

def ensemble_predict(data, models, device='cpu'):
    """
    Run ensemble prediction. Returns per-property mean, std, cv.

    Returns dict: {property_name: {'pred': float, 'std': float, 'cv': float}}
    """
    all_preds = []
    batch = Batch.from_data_list([data]).to(device)

    for model in models:
        with torch.no_grad():
            out = model(batch)
            if out.dim() == 1:
                out = out.unsqueeze(0)
            all_preds.append(out[0].cpu().numpy())

    all_preds = np.array(all_preds)  # (n_models, n_props)
    means = all_preds.mean(axis=0)
    stds = all_preds.std(axis=0)

    results = {}
    for i, prop in enumerate(PROPERTY_NAMES):
        pred = float(means[i])
        std = float(stds[i])
        cv = abs(std / pred) if abs(pred) > 1e-6 else float(std)
        results[prop] = {'pred': pred, 'std': std, 'cv': cv}

    return results


# =============================================================================
# SUBSTRUCTURE MASKING (OCCLUSION XAI)
# =============================================================================

def compute_attributions(data, best_model, device='cpu'):
    """
    Compute per-atom signed attributions via batched substructure masking.

    For each atom, zero its features and measure prediction change.
    Attribution = original_pred - masked_pred (signed).
    All masked graphs are batched into a single forward pass for speed.

    Returns dict: {property_name: np.array of shape (n_atoms,)}
    """
    best_model.eval()
    n_atoms = data.x.shape[0]

    # Base prediction
    batch = Batch.from_data_list([data]).to(device)
    with torch.no_grad():
        out = best_model(batch)
        if out.dim() == 1:
            out = out.unsqueeze(0)
        base_preds = out[0].cpu().numpy()

    # Create all masked graphs at once
    masked_graphs = []
    for node_i in range(n_atoms):
        masked_data = data.clone()
        masked_x = data.x.clone()
        masked_x[node_i] = 0.0
        masked_data.x = masked_x
        masked_graphs.append(masked_data)

    # Single batched forward pass
    masked_batch = Batch.from_data_list(masked_graphs).to(device)
    with torch.no_grad():
        all_masked_out = best_model(masked_batch)
        if all_masked_out.dim() == 1:
            all_masked_out = all_masked_out.unsqueeze(0)
        all_masked_preds = all_masked_out.cpu().numpy()  # (n_atoms, n_props)

    attributions = {}
    for j, prop in enumerate(PROPERTY_NAMES):
        attributions[prop] = base_preds[j] - all_masked_preds[:, j]

    return attributions


# =============================================================================
# XAI SUMMARY STATISTICS
# =============================================================================

def summarize_xai(elements, attributions, predictions):
    """
    Compute element-level summary and scenario classification.

    Returns dict with per-property summaries.
    """
    summary = {}

    for prop in PROPERTY_NAMES:
        attrs = attributions[prop]
        pred = predictions[prop]['pred']
        cv = predictions[prop]['cv']
        pop_mean = PROPERTY_MEANS.get(prop, 0.0)

        # Consensus check on the scale of the property:
        # formation energy uses CV < 10%; band gap is floored at zero, so it uses
        # the absolute ensemble spread, sigma < 0.05 eV.
        if prop == 'band_gap':
            consensus = predictions[prop]['std'] < 0.05
        else:
            consensus = cv < 0.10

        # Agreement check: does attribution direction match prediction vs mean?
        if pred > pop_mean:
            # Prediction above mean -> expect positive attributions
            expected_sign = 1.0
        else:
            expected_sign = -1.0

        matching = sum(1 for a in attrs if np.sign(a) == expected_sign)
        sign_frac = matching / len(attrs) if len(attrs) > 0 else 0.0
        mean_attr_sign = np.sign(np.mean(attrs)) if len(attrs) > 0 else 0.0
        agreement = (sign_frac >= 0.70) or (mean_attr_sign == expected_sign)

        # Scenario classification
        if consensus and agreement:
            scenario = 'A'
        elif consensus and not agreement:
            scenario = 'B'
        elif not consensus and agreement:
            scenario = 'C'
        else:
            scenario = 'D'

        scenario_labels = {
            'A': 'Trustworthy',
            'B': 'Overconfident',
            'C': 'Underconfident',
            'D': 'Unreliable',
        }

        # Element-level breakdown
        elem_summary = defaultdict(lambda: {'attrs': [], 'count': 0})
        for i, elem in enumerate(elements):
            elem_summary[elem]['attrs'].append(attrs[i])
            elem_summary[elem]['count'] += 1

        elem_table = []
        for elem in sorted(elem_summary.keys()):
            es = elem_summary[elem]
            arr = np.array(es['attrs'])
            is_metal = elem in METALS
            elem_table.append({
                'element': elem,
                'count': es['count'],
                'mean_attr': float(np.mean(arr)),
                'abs_mean': float(np.mean(np.abs(arr))),
                'is_metal': is_metal,
                'role': 'Stabilizing' if np.mean(arr) < 0 else 'Destabilizing',
            })

        # Sort by absolute mean attribution (most important first)
        elem_table.sort(key=lambda x: x['abs_mean'], reverse=True)

        # Metal vs non-metal fraction
        metal_abs = sum(abs(attrs[i]) for i, e in enumerate(elements) if e in METALS)
        total_abs = sum(abs(a) for a in attrs)
        metal_frac = metal_abs / total_abs if total_abs > 1e-8 else 0.5

        summary[prop] = {
            'prediction': pred,
            'ensemble_std': predictions[prop]['std'],
            'ensemble_cv': cv,
            'scenario': scenario,
            'scenario_label': scenario_labels[scenario],
            'consensus': consensus,
            'agreement': agreement,
            'sign_match_frac': sign_frac,
            'metal_attribution_frac': metal_frac,
            'element_table': elem_table,
            'unit': PROPERTY_UNITS[prop],
            'label': PROPERTY_LABELS[prop],
        }

    return summary


# =============================================================================
# 3D PLOTLY VISUALIZATION
# =============================================================================

def create_3d_visualization(structure, elements, attributions, prop, title=""):
    """
    Create interactive 3D plotly figure of crystal structure colored by attribution.

    Blue = stabilizing (negative attr for Ef), Red = destabilizing (positive attr for Ef).
    """
    import plotly.graph_objects as go

    attrs = attributions[prop]
    coords = structure.cart_coords

    # Color mapping: blue-white-red diverging
    abs_max = max(abs(attrs.max()), abs(attrs.min()), 0.01)

    # Atom scatter
    colors = attrs
    sizes = 14 + 14 * (np.abs(attrs) / abs_max)

    # Element labels for hover
    hover_text = [
        f"<b>{elem}</b> (site {i})<br>"
        f"Attribution: {attrs[i]:+.4f} {PROPERTY_UNITS[prop]}<br>"
        f"{'Stabilizing' if attrs[i] < 0 else 'Destabilizing'}<br>"
        f"Coords: ({coords[i][0]:.2f}, {coords[i][1]:.2f}, {coords[i][2]:.2f})"
        for i, elem in enumerate(elements)
    ]

    atom_trace = go.Scatter3d(
        x=coords[:, 0], y=coords[:, 1], z=coords[:, 2],
        mode='markers+text',
        marker=dict(
            size=sizes,
            color=colors,
            colorscale='RdBu_r',
            cmid=0,
            cmin=-abs_max,
            cmax=abs_max,
            colorbar=dict(
                title=dict(text=f"Attribution ({PROPERTY_UNITS[prop]})"),
                thickness=15,
                len=0.6,
            ),
            opacity=0.9,
            line=dict(width=0.5, color='black'),
        ),
        text=[elem for elem in elements],
        textposition='top center',
        textfont=dict(size=10, color='black'),
        hovertext=hover_text,
        hoverinfo='text',
        name='Atoms',
    )

    traces = [atom_trace]

    # Unit cell wireframe
    try:
        lattice = structure.lattice
        a, b, c = lattice.matrix
        origin = np.array([0, 0, 0])
        corners = [origin, a, b, c, a+b, a+c, b+c, a+b+c]

        edges = [
            (0,1), (0,2), (0,3), (1,4), (1,5), (2,4),
            (2,6), (3,5), (3,6), (4,7), (5,7), (6,7),
        ]
        for i0, i1 in edges:
            p0, p1 = corners[i0], corners[i1]
            traces.append(go.Scatter3d(
                x=[p0[0], p1[0]], y=[p0[1], p1[1]], z=[p0[2], p1[2]],
                mode='lines',
                line=dict(color='#94a3b8', width=2),
                showlegend=False,
                hoverinfo='skip',
            ))
    except Exception:
        pass

    # Bonds: an atom pair is bonded if the distance is within 25% of either atom's nearest-neighbour distance
    try:
        neighbors = structure.get_all_neighbors(4.5, include_index=True)
        nn = [min((n[1] for n in sn), default=0.0) for sn in neighbors]
        bond_x, bond_y, bond_z = [], [], []
        for i, site_neighbors in enumerate(neighbors):
            for neighbor in site_neighbors:
                j = neighbor[2]; d = neighbor[1]
                if d > 1.25 * min(max(nn[i], 1e-6), 1e9) and d > 1.25 * max(nn[j], 1e-6):
                    continue
                # half-bond from atom i toward its neighbour (complete when both ends are in the cell)
                p0 = coords[i]; p1 = p0 + 0.5 * (np.array(neighbor[0].coords) - p0)
                bond_x.extend([p0[0], p1[0], None]); bond_y.extend([p0[1], p1[1], None]); bond_z.extend([p0[2], p1[2], None])
        if bond_x:
            traces.append(go.Scatter3d(
                x=bond_x, y=bond_y, z=bond_z, mode='lines',
                line=dict(color='#64748b', width=5), showlegend=False, hoverinfo='skip'))
    except Exception:
        pass

    prop_label = PROPERTY_LABELS.get(prop, prop)
    fig = go.Figure(data=traces)
    ax = dict(visible=False, showbackground=False, showgrid=False, zeroline=False)
    fig.update_layout(
        title=dict(text=title or f"XAI: {prop_label}", font=dict(size=16)),
        scene=dict(xaxis=ax, yaxis=ax, zaxis=ax, aspectmode='data', bgcolor='white',
                   camera=dict(eye=dict(x=1.35, y=1.35, z=0.9))),
        height=620,
        margin=dict(l=0, r=0, t=50, b=0),
        paper_bgcolor='white',
        showlegend=False,
    )

    return fig
