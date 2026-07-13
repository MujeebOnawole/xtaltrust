"""
ablate_stat_val.py - Edge-type ablation: 4 typed relations vs 1 collapsed relation.

Answers the reviewer question "does the 4-way electronegativity-typed edge scheme
actually help, versus a single untyped relation over the same connectivity?"

Design (mirrors the tmGNN-XAI METAL-COORD ablation, "all other details unchanged"):
  - Same graphs (data/processed/mineral_graphs.pt), same 3x5 RepeatedKFold splits
    (random_state=42), same hyperparameters (results/best_hyperparameters.json),
    same training loop (imports train_fold from the main stat_val.py).
  - The ONLY change: every edge_type is set to 0 and the model is built with
    num_edge_types=1. Connectivity, node features, and everything else are identical.

Two modes:
  --mode collapsed  (default) : single relation  -> the ablation
  --mode control              : keep 4 typed relations -> reproduces the main run
                                (sanity check that this harness matches stat_val.py)

Outputs (under --output_dir, default results_ablation_<mode>/):
  cv_results/checkpoints/*.pt, cv_results/cv_fold_results.csv, cv_summary.json

Usage:
    python ablate_stat_val.py --mode collapsed --n_repeats 3 --n_folds 5
"""

import os
import sys
import json
import argparse
import logging
from datetime import datetime

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import RepeatedKFold
from torch_geometric.loader import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import get_config, NUM_EDGE_TYPES
from model import create_model
from data_module import load_dataset
from stat_val import train_fold  # reuse the EXACT training loop

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def collapse_edges(graph):
    """Return a shallow copy with edge_type set to a single relation (all zeros)."""
    g = graph.clone()
    g.edge_type = torch.zeros_like(graph.edge_type)
    return g


def run_ablation(config, mode='collapsed', n_repeats=3, n_folds=5, hp_source_dir=None):
    graphs_path = os.path.join(config.processed_dir, 'mineral_graphs.pt')
    meta_path = os.path.join(config.processed_dir, 'mineral_meta.csv')

    graphs, meta_df = load_dataset(graphs_path, meta_path, config.property_names)
    node_feature_dim = graphs[0].x.shape[1]

    # Build train+val list in the SAME order stat_val.py uses -> identical CV folds
    train_val_mask = meta_df['group'].isin(['training', 'validation'])
    train_val_indices = [i for i in meta_df[train_val_mask].index.tolist() if i < len(graphs)]
    train_val_graphs = [graphs[i] for i in train_val_indices]
    logger.info(f"Mode={mode} | Train+Val: {len(train_val_graphs)} | feature_dim={node_feature_dim}")

    if mode == 'collapsed':
        num_edge_types = 1
        train_val_graphs = [collapse_edges(g) for g in train_val_graphs]
    elif mode == 'control':
        num_edge_types = NUM_EDGE_TYPES
    else:
        raise ValueError(f"Unknown mode: {mode}")
    logger.info(f"num_edge_types = {num_edge_types}")

    # Reuse the tuned hyperparameters, unchanged (isolates the edge-typing effect).
    # MUST come from the MAIN results dir, not config.output_dir: main() reassigns
    # output_dir to the fresh results_ablation_<mode>/ dir, which never contains
    # best_hyperparameters.json. Reading it from there silently defaulted to 128/3
    # while the trained main model is 256/4, confounding edge-typing with capacity.
    # Hard-abort on a missing file rather than train the ablation at the wrong size.
    hp_dir = hp_source_dir or config.output_dir
    hp_path = os.path.join(hp_dir, 'best_hyperparameters.json')
    if not os.path.exists(hp_path):
        raise FileNotFoundError(
            f"best_hyperparameters.json not found at {hp_path}. The ablation must use the "
            "SAME hyperparameters as the main run; refusing to fall back to defaults "
            "(that would confound edge-typing with model capacity). Transfer the main "
            "results/best_hyperparameters.json or pass --hp_source_dir.")
    hp = json.load(open(hp_path))
    logger.info(f"Loaded hyperparameters from {hp_path}: "
                f"hidden_dim={hp.get('hidden_dim')}, num_conv_layers={hp.get('num_conv_layers')}")

    stats_path = config.property_stats_path
    property_stats = json.load(open(stats_path)) if os.path.exists(stats_path) else {}

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    weights_list = [property_stats.get(p, {}).get('normalized_weight', 1.0)
                    for p in config.property_names]
    property_weights = torch.tensor(weights_list, dtype=torch.float32, device=device)

    ckpt_dir = os.path.join(config.output_dir, 'cv_results', 'checkpoints')
    os.makedirs(ckpt_dir, exist_ok=True)

    rkf = RepeatedKFold(n_splits=n_folds, n_repeats=n_repeats, random_state=42)
    results = []

    for fold_idx, (train_idx, val_idx) in enumerate(rkf.split(train_val_graphs)):
        repeat_num = fold_idx // n_folds
        fold_num = fold_idx % n_folds
        logger.info(f"\n--- [{mode}] Repeat {repeat_num+1}/{n_repeats}, Fold {fold_num+1}/{n_folds} ---")

        tr = [train_val_graphs[i] for i in train_idx]
        va = [train_val_graphs[i] for i in val_idx]
        train_loader = DataLoader(tr, batch_size=hp.get('batch_size', 32), shuffle=True)
        val_loader = DataLoader(va, batch_size=hp.get('batch_size', 32), shuffle=False)

        model = create_model(
            node_feature_dim=node_feature_dim,
            hidden_dim=hp.get('hidden_dim', 128),
            num_conv_layers=hp.get('num_conv_layers', 3),
            num_edge_types=num_edge_types,
            dropout=hp.get('dropout', 0.2),
            num_properties=len(config.property_names),
            property_names=config.property_names,
        )

        mae_dict, best_state = train_fold(
            model, train_loader, val_loader, device,
            hp.get('learning_rate', 1e-3), hp.get('weight_decay', 1e-5),
            config, property_weights=property_weights,
        )
        primary_mae = mae_dict.get(config.primary_property, float('nan'))
        logger.info(f"  {config.primary_property} MAE = {primary_mae:.4f}")

        ckpt_path = os.path.join(ckpt_dir, f"repeat{repeat_num}_fold{fold_num}_best.pt")
        torch.save({
            'model_state_dict': best_state,
            'val_mae': primary_mae,
            'val_mae_dict': mae_dict,
            'repeat': repeat_num, 'fold': fold_num,
            'hyperparameters': hp,
            'property_names': config.property_names,
            'num_edge_types': num_edge_types,
            'ablation_mode': mode,
        }, ckpt_path)

        row = {'repeat': repeat_num, 'fold': fold_num}
        for prop, mae in mae_dict.items():
            row[f'{prop}_mae'] = mae
        results.append(row)

    # Summary
    results_df = pd.DataFrame(results)
    results_dir = os.path.join(config.output_dir, 'cv_results')
    os.makedirs(results_dir, exist_ok=True)
    results_df.to_csv(os.path.join(results_dir, 'cv_fold_results.csv'), index=False)

    summary = {'mode': mode, 'num_edge_types': num_edge_types,
               'n_repeats': n_repeats, 'n_folds': n_folds, 'total_folds': len(results),
               'property_names': config.property_names}
    for prop in config.property_names:
        col = f'{prop}_mae'
        if col in results_df.columns:
            maes = results_df[col].dropna().values
            if len(maes):
                summary[f'{prop}_mae'] = {
                    'mean': float(np.mean(maes)), 'std': float(np.std(maes)),
                    'min': float(np.min(maes)), 'max': float(np.max(maes)),
                }
    with open(os.path.join(config.output_dir, 'cv_summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)

    logger.info("\n" + "=" * 60)
    logger.info(f"ABLATION CV SUMMARY (mode={mode}, num_edge_types={num_edge_types})")
    logger.info("=" * 60)
    for prop in config.property_names:
        key = f'{prop}_mae'
        if key in summary:
            s = summary[key]
            logger.info(f"{prop}: MAE = {s['mean']:.4f} +/- {s['std']:.4f}")
    return summary


def main():
    parser = argparse.ArgumentParser(description='Edge-type ablation CV for XtalTrust')
    parser.add_argument('--mode', choices=['collapsed', 'control'], default='collapsed')
    parser.add_argument('--n_repeats', type=int, default=3)
    parser.add_argument('--n_folds', type=int, default=5)
    parser.add_argument('--output_dir', type=str, default=None,
                        help='Default: <mineral_root>/results_ablation_<mode>')
    parser.add_argument('--hp_source_dir', type=str, default=None,
                        help='Dir holding the main best_hyperparameters.json '
                             '(default: main results/ dir, before the output_dir override)')
    args = parser.parse_args()

    config = get_config()
    # Capture the main results dir (source of best_hyperparameters.json) BEFORE the
    # output_dir override repoints it at the fresh ablation dir.
    hp_source_dir = args.hp_source_dir or config.output_dir
    if args.output_dir:
        config.output_dir = args.output_dir
    else:
        config.output_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), f'results_ablation_{args.mode}')
    os.makedirs(config.output_dir, exist_ok=True)

    logger.info(f"Edge-type ablation | mode={args.mode} | output={config.output_dir}")
    logger.info(f"Hyperparameter source: {hp_source_dir}")
    logger.info(f"Start: {datetime.now()}")
    run_ablation(config, args.mode, args.n_repeats, args.n_folds, hp_source_dir=hp_source_dir)
    logger.info(f"End: {datetime.now()}")


if __name__ == '__main__':
    main()
