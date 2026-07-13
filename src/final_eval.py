"""
final_eval.py - Ensemble Evaluation on Test Set for XtalTrust

Usage:
    python final_eval.py --top_k 5
"""

import os
import json
import argparse
import glob
import torch
import numpy as np
import pandas as pd
from torch_geometric.loader import DataLoader
from datetime import datetime
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import logging

from config import get_config, NUM_EDGE_TYPES
from model import create_model
from data_module import load_dataset, get_data_splits
from loss import compute_per_property_mae

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def load_ensemble(ckpt_dir, config, hp, device, node_feature_dim, top_k=5):
    ckpt_files = glob.glob(os.path.join(ckpt_dir, '*.pt'))
    if not ckpt_files:
        raise FileNotFoundError(f"No checkpoints in {ckpt_dir}")

    checkpoints = []
    for f in ckpt_files:
        ckpt = torch.load(f, map_location='cpu', weights_only=False)
        checkpoints.append((f, ckpt.get('val_mae', float('inf')), ckpt))

    checkpoints.sort(key=lambda x: x[1])
    top = checkpoints[:top_k]

    logger.info(f"Loading top {len(top)} models:")
    for f, mae, _ in top:
        logger.info(f"  {os.path.basename(f)}: MAE = {mae:.4f}")

    models = []
    for _, _, ckpt in top:
        model = create_model(
            node_feature_dim=node_feature_dim,
            hidden_dim=hp.get('hidden_dim', 128),
            num_conv_layers=hp.get('num_conv_layers', 3),
            num_edge_types=NUM_EDGE_TYPES,
            dropout=0.0,  # No dropout at inference
            num_properties=len(config.property_names),
            property_names=config.property_names,
        )
        model.load_state_dict(ckpt['model_state_dict'])
        model.to(device)
        model.eval()
        models.append(model)

    return models


def ensemble_predict(models, loader, device, num_properties):
    all_preds, all_targets = [], []

    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            model_preds = []
            for model in models:
                preds = model(batch)
                if preds.dim() == 1:
                    preds = preds.unsqueeze(1)
                model_preds.append(preds.cpu().numpy())

            all_preds.append(np.mean(model_preds, axis=0))

            targets = batch.y
            if targets.dim() == 1 and num_properties > 1:
                targets = targets.view(-1, num_properties)
            elif targets.dim() == 1:
                targets = targets.unsqueeze(1)
            all_targets.append(targets.cpu().numpy())

    return np.concatenate(all_preds), np.concatenate(all_targets)


def evaluate_ensemble(config, top_k=5):
    graphs_path = os.path.join(config.processed_dir, 'mineral_graphs.pt')
    meta_path = os.path.join(config.processed_dir, 'mineral_meta.csv')
    ckpt_dir = os.path.join(config.output_dir, 'cv_results', 'checkpoints')

    graphs, meta_df = load_dataset(graphs_path, meta_path, config.property_names)
    _, _, test_graphs = get_data_splits(graphs, meta_df)

    node_feature_dim = graphs[0].x.shape[1]
    logger.info(f"Test set: {len(test_graphs)} minerals")

    if not test_graphs:
        logger.warning("No test data!")
        return None

    hp_path = os.path.join(config.output_dir, 'best_hyperparameters.json')
    hp = json.load(open(hp_path)) if os.path.exists(hp_path) else {}

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    models = load_ensemble(ckpt_dir, config, hp, device, node_feature_dim, top_k)

    test_loader = DataLoader(test_graphs, batch_size=32, shuffle=False)
    num_props = len(config.property_names)
    preds, targets = ensemble_predict(models, test_loader, device, num_props)

    # Per-property metrics
    results = {
        'ensemble_size': len(models),
        'test_samples': len(test_graphs),
        'property_names': config.property_names,
    }

    for i, prop in enumerate(config.property_names):
        mask = ~np.isnan(targets[:, i])
        if mask.sum() > 0:
            y_true = targets[mask, i]
            y_pred = preds[mask, i]
            results[prop] = {
                'mae': float(mean_absolute_error(y_true, y_pred)),
                'rmse': float(np.sqrt(mean_squared_error(y_true, y_pred))),
                'r2': float(r2_score(y_true, y_pred)) if len(y_true) > 1 else 0.0,
                'n_samples': int(mask.sum()),
            }

    # Save
    with open(os.path.join(config.output_dir, 'ensemble_summary.json'), 'w') as f:
        json.dump(results, f, indent=2)

    pred_df = pd.DataFrame()
    for i, prop in enumerate(config.property_names):
        pred_df[f'{prop}_true'] = targets[:, i]
        pred_df[f'{prop}_pred'] = preds[:, i]
    pred_df.to_csv(os.path.join(config.output_dir, 'test_predictions.csv'), index=False)

    # Print
    logger.info("\n" + "="*60)
    logger.info("ENSEMBLE TEST RESULTS")
    logger.info("="*60)
    for prop in config.property_names:
        if prop in results:
            r = results[prop]
            logger.info(f"{prop}: MAE={r['mae']:.4f}, RMSE={r['rmse']:.4f}, R2={r['r2']:.3f}")

    return results


def main():
    parser = argparse.ArgumentParser(description='Ensemble eval for XtalTrust')
    parser.add_argument('--top_k', type=int, default=5)
    parser.add_argument('--output_dir', type=str, default=None)
    args = parser.parse_args()

    config = get_config()
    if args.output_dir:
        config.output_dir = args.output_dir

    logger.info(f"XtalTrust Ensemble Evaluation")
    logger.info(f"Start: {datetime.now()}")
    evaluate_ensemble(config, args.top_k)
    logger.info(f"End: {datetime.now()}")


if __name__ == '__main__':
    main()
