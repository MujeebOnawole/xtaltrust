"""
ablate_eval.py - Evaluate the collapsed-edge ensemble on the held-out test set and
build the FULL-vs-ABLATED comparison table (the paper's edge-ablation result).

Loads the top-k ablation checkpoints, re-evaluates on the SAME test split
(group == 'test'), collapsing edges to a single relation, and reports per-property
MAE / RMSE / R2 / Spearman. Full-model metrics are read from the main results dir
so the two rows are directly comparable, mirroring tmGNN-XAI Table 3.

Usage:
    python ablate_eval.py --ablation_dir <mineral_root>/results_ablation_collapsed --top_k 5
"""

import os
import sys
import json
import glob
import argparse
import logging

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from torch_geometric.data import Batch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import get_config
from model import create_model
from data_module import load_dataset, get_data_splits

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def collapse_edges(graph):
    g = graph.clone()
    g.edge_type = torch.zeros_like(graph.edge_type)
    return g


def load_ablation_ensemble(ckpt_dir, node_feature_dim, property_names, device, top_k=5):
    files = glob.glob(os.path.join(ckpt_dir, '*.pt'))
    if not files:
        raise FileNotFoundError(f"No checkpoints in {ckpt_dir}")
    cks = []
    for f in files:
        ck = torch.load(f, map_location='cpu', weights_only=False)
        cks.append((ck.get('val_mae', float('inf')), ck))
    cks.sort(key=lambda x: x[0])
    models, num_edge_types = [], None
    for mae, ck in cks[:top_k]:
        num_edge_types = ck.get('num_edge_types', 1)
        hp = ck.get('hyperparameters', {})
        m = create_model(
            node_feature_dim=node_feature_dim,
            hidden_dim=hp.get('hidden_dim', 128),
            num_conv_layers=hp.get('num_conv_layers', 3),
            num_edge_types=num_edge_types,
            dropout=0.0,
            num_properties=len(property_names),
            property_names=property_names,
        )
        m.load_state_dict(ck['model_state_dict'])
        m.to(device).eval()
        models.append(m)
    logger.info(f"Loaded {len(models)} ablation models (num_edge_types={num_edge_types})")
    return models


def metrics(pred, true):
    mask = ~np.isnan(true)
    p, t = pred[mask], true[mask]
    mae = float(np.mean(np.abs(p - t)))
    rmse = float(np.sqrt(np.mean((p - t) ** 2)))
    ss_res = np.sum((t - p) ** 2)
    ss_tot = np.sum((t - np.mean(t)) ** 2)
    r2 = float(1 - ss_res / ss_tot) if ss_tot > 0 else float('nan')
    rho = float(spearmanr(p, t).correlation) if len(t) > 2 else float('nan')
    return {'mae': mae, 'rmse': rmse, 'r2': r2, 'spearman': rho, 'n': int(mask.sum())}


def main():
    parser = argparse.ArgumentParser(description='Evaluate collapsed-edge ablation on test set')
    parser.add_argument('--ablation_dir', type=str, default=None,
                        help='Ablation results dir (default results_ablation_collapsed)')
    parser.add_argument('--full_results_dir', type=str, default=None,
                        help='Main pipeline results dir (default <root>/results)')
    parser.add_argument('--top_k', type=int, default=5)
    args = parser.parse_args()

    config = get_config()
    ablation_dir = args.ablation_dir or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results_ablation_collapsed')
    full_dir = args.full_results_dir or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    graphs_path = os.path.join(config.processed_dir, 'mineral_graphs.pt')
    meta_path = os.path.join(config.processed_dir, 'mineral_meta.csv')
    graphs, meta_df = load_dataset(graphs_path, meta_path, config.property_names)
    _, _, test_graphs = get_data_splits(graphs, meta_df)
    node_feature_dim = graphs[0].x.shape[1]
    logger.info(f"Test minerals: {len(test_graphs)}")

    ckpt_dir = os.path.join(ablation_dir, 'cv_results', 'checkpoints')
    models = load_ablation_ensemble(ckpt_dir, node_feature_dim, config.property_names, device, args.top_k)

    # Ensemble predictions on the collapsed-edge test graphs
    preds = np.full((len(test_graphs), len(config.property_names)), np.nan)
    trues = np.full_like(preds, np.nan)
    for i, g in enumerate(test_graphs):
        gc = collapse_edges(g)
        batch = Batch.from_data_list([gc]).to(device)
        member = []
        with torch.no_grad():
            for m in models:
                out = m(batch)
                if out.dim() == 1:
                    out = out.unsqueeze(0)
                member.append(out[0].cpu().numpy())
        preds[i] = np.mean(member, axis=0)
        if g.y is not None:
            trues[i] = g.y.numpy()

    ablated = {p: metrics(preds[:, j], trues[:, j]) for j, p in enumerate(config.property_names)}

    # Full-model metrics: prefer test_predictions.csv (lets us recompute Spearman),
    # fall back to ensemble_summary.json.
    full = {}
    tp_path = os.path.join(full_dir, 'test_predictions.csv')
    if os.path.exists(tp_path):
        tdf = pd.read_csv(tp_path)
        for p in config.property_names:
            pc, tc = f'{p}_pred', f'{p}_true'
            if pc in tdf.columns and tc in tdf.columns:
                full[p] = metrics(tdf[pc].values, tdf[tc].values)
    if not full:
        es_path = os.path.join(full_dir, 'ensemble_summary.json')
        if os.path.exists(es_path):
            es = json.load(open(es_path))
            for p in config.property_names:
                full[p] = es.get(p, es.get('metrics', {}).get(p, {}))

    # Comparison table (FULL -> COLLAPSED)
    comparison = {'ablation_dir': ablation_dir, 'full_results_dir': full_dir, 'per_property': {}}
    logger.info("\n" + "=" * 78)
    logger.info(f"{'property':<28}{'FULL MAE':>12}{'COLLAPSE':>12}{'dMAE%':>10}{'dR2':>10}")
    logger.info("=" * 78)
    for p in config.property_names:
        a = ablated[p]
        f = full.get(p, {})
        fmae, fr2 = f.get('mae', np.nan), f.get('r2', np.nan)
        dmae_pct = (a['mae'] - fmae) / fmae * 100 if fmae and not np.isnan(fmae) else np.nan
        dr2 = a['r2'] - fr2 if not np.isnan(fr2) else np.nan
        drho = a['spearman'] - f.get('spearman', np.nan) if f.get('spearman') is not None else np.nan
        comparison['per_property'][p] = {
            'full': f, 'collapsed': a,
            'delta_mae_pct': None if np.isnan(dmae_pct) else float(dmae_pct),
            'delta_r2': None if np.isnan(dr2) else float(dr2),
            'delta_spearman': None if (drho is None or np.isnan(drho)) else float(drho),
        }
        logger.info(f"{p:<28}{fmae:>12.4f}{a['mae']:>12.4f}{dmae_pct:>10.2f}{dr2:>10.4f}")
    logger.info("=" * 78)
    logger.info("Positive dMAE% / negative dR2 = performance DROPS when edges are collapsed "
                "(i.e. the 4-way typing helped).")

    out_path = os.path.join(ablation_dir, 'ablation_comparison.json')
    with open(out_path, 'w') as f:
        json.dump(comparison, f, indent=2)
    logger.info(f"\nSaved: {out_path}")


if __name__ == '__main__':
    main()
