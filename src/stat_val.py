"""
stat_val.py - Statistical Validation (Repeated K-Fold CV) for XtalTrust

Usage:
    python stat_val.py --n_repeats 2 --n_folds 5
"""

import os
import json
import argparse
import torch
import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedKFold
from torch_geometric.loader import DataLoader
from datetime import datetime
import logging

from config import get_config, NUM_EDGE_TYPES
from model import create_model
from data_module import load_dataset
from loss import mtl_loss, compute_per_property_mae

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def train_fold(model, train_loader, val_loader, device, lr, wd, config,
               max_epochs=200, patience=25, property_weights=None):
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)

    num_properties = len(config.property_names)
    best_val_mae = float('inf')
    best_state = None
    best_mae_dict = {}
    no_improve = 0

    for epoch in range(max_epochs):
        # Train
        model.train()
        train_loss = 0
        n_batches = 0
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            preds = model(batch)
            targets = batch.y

            if targets.dim() == 1 and num_properties > 1:
                targets = targets.view(-1, num_properties)
            elif targets.dim() == 1:
                targets = targets.unsqueeze(1)
            if preds.dim() == 1:
                preds = preds.unsqueeze(1)

            loss, _ = mtl_loss(preds, targets, property_weights)
            if loss.requires_grad:
                loss.backward()
                optimizer.step()
            train_loss += loss.item()
            n_batches += 1
        train_loss /= max(n_batches, 1)

        # Validate
        model.eval()
        val_preds, val_targets = [], []
        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(device)
                preds = model(batch)
                targets = batch.y
                if targets.dim() == 1 and num_properties > 1:
                    targets = targets.view(-1, num_properties)
                elif targets.dim() == 1:
                    targets = targets.unsqueeze(1)
                if preds.dim() == 1:
                    preds = preds.unsqueeze(1)
                val_preds.append(preds.cpu().numpy())
                val_targets.append(targets.cpu().numpy())

        val_preds = np.concatenate(val_preds)
        val_targets = np.concatenate(val_targets)
        mae_dict = compute_per_property_mae(val_preds, val_targets, config.property_names)

        primary_mae = mae_dict.get(config.primary_property, float('inf'))
        scheduler.step(primary_mae)

        if (epoch + 1) % 20 == 0:
            logger.info(f"  Epoch {epoch+1:3d} | Loss: {train_loss:.4f} | "
                       f"{config.primary_property} MAE: {primary_mae:.4f}")

        if primary_mae < best_val_mae:
            best_val_mae = primary_mae
            best_mae_dict = mae_dict.copy()
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                logger.info(f"  Early stopping at epoch {epoch+1}")
                break

    return best_mae_dict, best_state


def run_statistical_validation(config, n_repeats=2, n_folds=5):
    graphs_path = os.path.join(config.processed_dir, 'mineral_graphs.pt')
    meta_path = os.path.join(config.processed_dir, 'mineral_meta.csv')

    graphs, meta_df = load_dataset(graphs_path, meta_path, config.property_names)
    node_feature_dim = graphs[0].x.shape[1]
    logger.info(f"Loaded {len(graphs)} minerals, feature_dim={node_feature_dim}")

    # Train+val only
    train_val_mask = meta_df['group'].isin(['training', 'validation'])
    train_val_indices = [i for i in meta_df[train_val_mask].index.tolist() if i < len(graphs)]
    train_val_graphs = [graphs[i] for i in train_val_indices]
    logger.info(f"Train+Val: {len(train_val_graphs)}")

    # Load hyperparameters
    hp_path = os.path.join(config.output_dir, 'best_hyperparameters.json')
    hp = json.load(open(hp_path)) if os.path.exists(hp_path) else {
        'hidden_dim': 128, 'num_conv_layers': 3, 'dropout': 0.2,
        'learning_rate': 1e-3, 'weight_decay': 1e-5, 'batch_size': 32
    }

    # Property weights
    stats_path = config.property_stats_path
    property_stats = json.load(open(stats_path)) if os.path.exists(stats_path) else {}

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    weights_list = [property_stats.get(p, {}).get('normalized_weight', 1.0) for p in config.property_names]
    property_weights = torch.tensor(weights_list, dtype=torch.float32, device=device)

    # Results storage
    results = []
    ckpt_dir = os.path.join(config.output_dir, 'cv_results', 'checkpoints')
    os.makedirs(ckpt_dir, exist_ok=True)

    rkf = RepeatedKFold(n_splits=n_folds, n_repeats=n_repeats, random_state=42)

    for fold_idx, (train_idx, val_idx) in enumerate(rkf.split(train_val_graphs)):
        repeat_num = fold_idx // n_folds
        fold_num = fold_idx % n_folds
        logger.info(f"\n--- Repeat {repeat_num+1}/{n_repeats}, Fold {fold_num+1}/{n_folds} ---")

        train_fold_graphs = [train_val_graphs[i] for i in train_idx]
        val_fold_graphs = [train_val_graphs[i] for i in val_idx]

        train_loader = DataLoader(train_fold_graphs, batch_size=hp.get('batch_size', 32), shuffle=True)
        val_loader = DataLoader(val_fold_graphs, batch_size=hp.get('batch_size', 32), shuffle=False)

        model = create_model(
            node_feature_dim=node_feature_dim,
            hidden_dim=hp.get('hidden_dim', 128),
            num_conv_layers=hp.get('num_conv_layers', 3),
            num_edge_types=NUM_EDGE_TYPES,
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

        # Save checkpoint
        ckpt_path = os.path.join(ckpt_dir, f"repeat{repeat_num}_fold{fold_num}_best.pt")
        torch.save({
            'model_state_dict': best_state,
            'val_mae': primary_mae,
            'val_mae_dict': mae_dict,
            'repeat': repeat_num,
            'fold': fold_num,
            'hyperparameters': hp,
            'property_names': config.property_names,
        }, ckpt_path)

        result = {'repeat': repeat_num, 'fold': fold_num}
        for prop, mae in mae_dict.items():
            result[f'{prop}_mae'] = mae
        results.append(result)

    # Summary
    results_df = pd.DataFrame(results)
    results_dir = os.path.join(config.output_dir, 'cv_results')
    os.makedirs(results_dir, exist_ok=True)
    results_df.to_csv(os.path.join(results_dir, 'cv_fold_results.csv'), index=False)

    summary = {
        'n_repeats': n_repeats, 'n_folds': n_folds,
        'total_folds': len(results),
        'property_names': config.property_names,
    }
    for prop in config.property_names:
        col = f'{prop}_mae'
        if col in results_df.columns:
            maes = results_df[col].dropna().values
            if len(maes) > 0:
                summary[f'{prop}_mae'] = {
                    'mean': float(np.mean(maes)),
                    'std': float(np.std(maes)),
                    'min': float(np.min(maes)),
                    'max': float(np.max(maes)),
                }

    for path in [os.path.join(results_dir, 'cv_statistics.json'),
                 os.path.join(config.output_dir, 'cv_summary.json')]:
        with open(path, 'w') as f:
            json.dump(summary, f, indent=2)

    logger.info("\n" + "="*60)
    logger.info("CROSS-VALIDATION SUMMARY")
    logger.info("="*60)
    for prop in config.property_names:
        key = f'{prop}_mae'
        if key in summary:
            s = summary[key]
            logger.info(f"{prop}: MAE = {s['mean']:.4f} +/- {s['std']:.4f}")

    return summary


def main():
    parser = argparse.ArgumentParser(description='Statistical validation for XtalTrust')
    parser.add_argument('--n_repeats', type=int, default=2)
    parser.add_argument('--n_folds', type=int, default=5)
    parser.add_argument('--output_dir', type=str, default=None)
    args = parser.parse_args()

    config = get_config()
    if args.output_dir:
        config.output_dir = args.output_dir

    logger.info(f"XtalTrust Statistical Validation")
    logger.info(f"Start: {datetime.now()}")
    run_statistical_validation(config, args.n_repeats, args.n_folds)
    logger.info(f"End: {datetime.now()}")


if __name__ == '__main__':
    main()
