"""
hyper.py - Optuna Hyperparameter Tuning for XtalTrust

3-fold internal CV on train+val set, normalized average MAE objective.

Usage:
    python hyper.py --n_trials 25
"""

import os
import json
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch_geometric.loader import DataLoader
from sklearn.model_selection import KFold
from datetime import datetime
import logging

try:
    import optuna
    from optuna.trial import Trial
except ImportError:
    raise ImportError("optuna required: pip install optuna")

from config import get_config, PROPERTY_NAMES, NONNEG_PROPERTIES, NUM_EDGE_TYPES
from model import create_model
from loss import masked_mse_loss, mtl_loss, compute_per_property_mae

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class EarlyStopping:
    def __init__(self, patience=10, min_delta=1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_score = None
        self.early_stop = False

    def __call__(self, val_loss):
        score = -val_loss
        if self.best_score is None:
            self.best_score = score
        elif score < self.best_score + self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.counter = 0
        return self.early_stop


def train_epoch(model, loader, optimizer, device, num_properties, property_weights=None):
    model.train()
    total_loss = 0
    n_batches = 0

    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad()
        outputs = model(batch)
        targets = batch.y

        if targets.dim() == 1 and num_properties > 1:
            targets = targets.view(-1, num_properties)
        elif targets.dim() == 1:
            targets = targets.unsqueeze(1)
        if outputs.dim() == 1:
            outputs = outputs.unsqueeze(1)

        loss, _ = mtl_loss(outputs, targets, property_weights)

        if loss.requires_grad:
            loss.backward()
            optimizer.step()

        total_loss += loss.item()
        n_batches += 1

    return total_loss / max(n_batches, 1)


def validate(model, loader, device, num_properties, property_names, property_stats):
    model.eval()
    all_preds, all_targets = [], []

    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            outputs = model(batch)
            targets = batch.y

            if targets.dim() == 1 and num_properties > 1:
                targets = targets.view(-1, num_properties)
            elif targets.dim() == 1:
                targets = targets.unsqueeze(1)
            if outputs.dim() == 1:
                outputs = outputs.unsqueeze(1)

            all_preds.append(outputs.cpu().numpy())
            all_targets.append(targets.cpu().numpy())

    if not all_preds:
        return float('inf')

    preds = np.concatenate(all_preds)
    targets = np.concatenate(all_targets)

    mae_dict = compute_per_property_mae(preds, targets, property_names)

    # Normalized average MAE (divide by std so all properties contribute equally)
    normalized_maes = []
    for prop, mae_val in mae_dict.items():
        std = property_stats.get(prop, {}).get('std', 1.0)
        normalized_maes.append(mae_val / std if std > 1e-8 else mae_val)

    return np.mean(normalized_maes)


def objective(trial, config, graphs, meta_df, device, node_feature_dim,
              property_weights, property_stats):
    hidden_dim = trial.suggest_categorical('hidden_dim', [64, 128, 256])
    num_conv_layers = trial.suggest_int('num_conv_layers', 2, 5)
    dropout = trial.suggest_float('dropout', 0.05, 0.4)
    learning_rate = trial.suggest_float('learning_rate', 1e-4, 1e-2, log=True)
    weight_decay = trial.suggest_float('weight_decay', 1e-6, 1e-3, log=True)
    batch_size = trial.suggest_categorical('batch_size', [16, 32, 64])

    # Train+val indices (exclude test)
    train_val_mask = meta_df['group'].isin(['training', 'validation'])
    train_val_indices = [i for i in meta_df[train_val_mask].index.tolist() if i < len(graphs)]

    num_properties = len(config.property_names)
    kfold = KFold(n_splits=3, shuffle=True, random_state=42)
    fold_maes = []

    for fold, (train_idx, val_idx) in enumerate(kfold.split(train_val_indices)):
        train_graphs = [graphs[train_val_indices[i]] for i in train_idx]
        val_graphs = [graphs[train_val_indices[i]] for i in val_idx]

        train_loader = DataLoader(train_graphs, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_graphs, batch_size=batch_size, shuffle=False)

        model = create_model(
            node_feature_dim=node_feature_dim,
            hidden_dim=hidden_dim,
            num_conv_layers=num_conv_layers,
            num_edge_types=NUM_EDGE_TYPES,
            dropout=dropout,
            num_properties=num_properties,
            property_names=config.property_names,
        ).to(device)

        optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
        early_stopping = EarlyStopping(patience=10)

        best_mae = float('inf')
        for epoch in range(50):
            train_epoch(model, train_loader, optimizer, device, num_properties, property_weights)
            val_mae = validate(model, val_loader, device, num_properties,
                             config.property_names, property_stats)

            if val_mae < best_mae:
                best_mae = val_mae

            if early_stopping(val_mae):
                break

            trial.report(val_mae, epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()

        fold_maes.append(best_mae)

    return np.mean(fold_maes)


def run_hyperparameter_search(config, n_trials=25):
    graphs_path = os.path.join(config.processed_dir, 'mineral_graphs.pt')
    meta_path = os.path.join(config.processed_dir, 'mineral_meta.csv')

    if not os.path.exists(graphs_path):
        raise FileNotFoundError(f"Graphs not found: {graphs_path}. Run build_data.py first.")

    graphs = torch.load(graphs_path, weights_only=False)
    meta_df = pd.read_csv(meta_path)

    node_feature_dim = graphs[0].x.shape[1]
    logger.info(f"Loaded {len(graphs)} graphs, node_feature_dim={node_feature_dim}")

    # Load property stats for normalized MAE
    stats_path = config.property_stats_path
    property_stats = {}
    if os.path.exists(stats_path):
        with open(stats_path) as f:
            property_stats = json.load(f)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Device: {device}")

    # Inverse-variance property weights
    weights_list = [property_stats.get(p, {}).get('normalized_weight', 1.0)
                    for p in config.property_names]
    property_weights = torch.tensor(weights_list, dtype=torch.float32, device=device)
    logger.info("Inverse-variance property weights:")
    for prop, w in zip(config.property_names, weights_list):
        logger.info(f"  {prop}: {w:.4f}")

    study = optuna.create_study(
        direction='minimize',
        study_name='mineral_rgcn_hp',
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=10)
    )

    study.optimize(
        lambda trial: objective(trial, config, graphs, meta_df, device,
                               node_feature_dim, property_weights, property_stats),
        n_trials=n_trials,
        show_progress_bar=True,
    )

    logger.info(f"\nBest trial: {study.best_trial.number}")
    logger.info(f"Best normalized MAE: {study.best_value:.4f}")
    for k, v in study.best_params.items():
        logger.info(f"  {k}: {v}")

    # Save
    results_dir = os.path.join(config.output_dir, 'hyper_results')
    os.makedirs(results_dir, exist_ok=True)

    best_params = study.best_params.copy()
    best_params['best_mae'] = study.best_value
    best_params['node_feature_dim'] = node_feature_dim

    for path in [os.path.join(results_dir, 'best_hyperparameters.json'),
                 os.path.join(config.output_dir, 'best_hyperparameters.json')]:
        with open(path, 'w') as f:
            json.dump(best_params, f, indent=2)

    # Save all trials
    trials_data = [{'number': t.number, 'value': t.value, 'params': t.params}
                   for t in study.trials if t.state.name == 'COMPLETE']
    with open(os.path.join(results_dir, 'all_trials.json'), 'w') as f:
        json.dump(trials_data, f, indent=2)

    return best_params


def main():
    parser = argparse.ArgumentParser(description='Hyperparameter tuning for XtalTrust')
    parser.add_argument('--n_trials', type=int, default=25)
    parser.add_argument('--output_dir', type=str, default=None)
    args = parser.parse_args()

    config = get_config()
    if args.output_dir:
        config.output_dir = args.output_dir

    logger.info(f"XtalTrust Hyperparameter Tuning")
    logger.info(f"Properties: {config.property_names}")
    logger.info(f"Start: {datetime.now()}")

    run_hyperparameter_search(config, args.n_trials)
    logger.info(f"End: {datetime.now()}")


if __name__ == '__main__':
    main()
