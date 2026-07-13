"""
xai.py - Explainable AI for XtalTrust

Substructure masking (occlusion) with Scenario A trustworthiness framework.
Exports colored CIF files with B-factors for iRASPA visualization.

Key differences from TMC xai.py:
- No SMILES/fragments — works on periodic crystal structures (CIF)
- Element-level attribution aggregation (metals vs anions vs network-formers)
- CIF B-factor export for 3D visualization in iRASPA
- Property means loaded from property_stats.json (not hardcoded)

Usage:
    python xai.py --top_k 5
    python xai.py --top_k 5 --export_cifs
    python xai.py --target_property formation_energy_per_atom
"""

import os
import json
import argparse
import glob
import warnings
from datetime import datetime
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data, Batch
from tqdm import tqdm
import logging

from config import (
    get_config, PROPERTY_NAMES, MINERAL_ELEMENTS, ELEMENT_TO_IDX,
    NUM_EDGE_TYPES, METALS,
)
from model import create_model
from data_module import load_dataset, get_data_splits

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Scenario A thresholds
CV_THRESHOLD = 0.10
AGREEMENT_THRESHOLD = 0.70
TOP_K_NODES = 5


# =============================================================================
# ENSEMBLE LOADING
# =============================================================================

def load_ensemble_models(ckpt_dir, config, hp, device, node_feature_dim, top_k=5):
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
    models = []
    for f, mae, ckpt in top:
        logger.info(f"  {os.path.basename(f)}: MAE = {mae:.4f}")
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

    return models, models[0]  # all models, best model


# =============================================================================
# SUBSTRUCTURE MASKING (OCCLUSION)
# =============================================================================

def substructure_masking_all_properties(model, data, device, property_names):
    """Compute signed attributions for ALL properties in one pass per node."""
    model.eval()
    n_nodes = data.x.shape[0]
    batch = Batch.from_data_list([data]).to(device)

    with torch.no_grad():
        output = model(batch)
        if output.dim() == 1:
            output = output.unsqueeze(0)
        base_preds = output[0].cpu().numpy()

    num_properties = len(base_preds)
    signed_attrs = {i: np.zeros(n_nodes) for i in range(num_properties)}

    for node_i in range(n_nodes):
        masked_data = data.clone()
        masked_x = data.x.clone()
        masked_x[node_i] = 0
        masked_data.x = masked_x

        masked_batch = Batch.from_data_list([masked_data]).to(device)
        with torch.no_grad():
            output = model(masked_batch)
            if output.dim() == 1:
                output = output.unsqueeze(0)
            masked_preds = output[0].cpu().numpy()

        for prop_i in range(num_properties):
            signed_attrs[prop_i][node_i] = base_preds[prop_i] - masked_preds[prop_i]

    # Map to property names
    signed_attrs = {property_names[i]: signed_attrs[i]
                   for i in range(min(len(property_names), num_properties))}
    magnitude_attrs = {k: np.abs(v) for k, v in signed_attrs.items()}

    return signed_attrs, magnitude_attrs, base_preds


# =============================================================================
# ENSEMBLE PREDICTION
# =============================================================================

def get_ensemble_prediction_all_properties(models, data, device, property_names):
    all_predictions = {prop: [] for prop in property_names}

    for model in models:
        model.eval()
        batch = Batch.from_data_list([data]).to(device)
        with torch.no_grad():
            output = model(batch)
            if output.dim() == 1:
                output = output.unsqueeze(0)
            preds = output[0].cpu().numpy()
            for i, prop in enumerate(property_names):
                if i < len(preds):
                    all_predictions[prop].append(preds[i])

    results = {}
    for prop in property_names:
        p = all_predictions[prop]
        mean_pred = np.mean(p) if p else 0.0
        std_pred = np.std(p) if p else 0.0
        cv = std_pred / abs(mean_pred) if abs(mean_pred) > 1e-8 else std_pred
        results[prop] = {'mean_pred': mean_pred, 'std_pred': std_pred, 'cv': cv}

    return results


# =============================================================================
# SCENARIO A CLASSIFICATION
# =============================================================================

def check_xai_agreement(signed_attrs, mean_pred, property_mean):
    """Dual criteria: either >=70% direction match OR mean attr has expected sign."""
    n = len(signed_attrs)
    expected_positive = mean_pred > property_mean

    if expected_positive:
        matching = np.sum(signed_attrs > 0)
    else:
        matching = np.sum(signed_attrs < 0)

    ratio = matching / n if n > 0 else 0.0
    criterion1 = ratio >= AGREEMENT_THRESHOLD

    mean_attr = np.mean(signed_attrs)
    criterion2 = (mean_attr > 0) if expected_positive else (mean_attr < 0)

    is_agreed = criterion1 or criterion2

    if criterion1 and criterion2:
        used = 'both'
    elif criterion1:
        used = 'ratio'
    elif criterion2:
        used = 'mean'
    else:
        used = 'none'

    return ratio, mean_attr, is_agreed, used


def classify_scenario(cv, is_agreed):
    high_consensus = cv < CV_THRESHOLD
    if high_consensus and is_agreed:
        return 'A', 'Trustworthy'
    elif high_consensus and not is_agreed:
        return 'B', 'Overconfident'
    elif not high_consensus and is_agreed:
        return 'C', 'Underconfident'
    else:
        return 'D', 'Unreliable'


# =============================================================================
# ELEMENT DECODING
# =============================================================================

def get_element_from_features(x_row):
    """Decode element name from one-hot in first 51 dims of node features."""
    onehot = x_row[:len(MINERAL_ELEMENTS)].numpy() if isinstance(x_row, torch.Tensor) else x_row[:len(MINERAL_ELEMENTS)]
    idx = np.argmax(onehot)
    if onehot[idx] > 0.5 and idx < len(MINERAL_ELEMENTS):
        return MINERAL_ELEMENTS[idx]
    return 'Unknown'


# =============================================================================
# CIF EXPORT WITH B-FACTORS
# =============================================================================

def export_cif_with_bfactors(cif_path, signed_attrs, output_path):
    """
    Export CIF with _atom_site_B_iso_or_equiv encoding XAI attributions.

    B-factor mapping:
        1  = most negative attribution
        50 = neutral (zero)
        99 = most positive attribution

    Args:
        cif_path: Path to original CIF file
        signed_attrs: Per-atom signed attribution array
        output_path: Path for output CIF
    """
    from pymatgen.core import Structure
    from pymatgen.io.cif import CifWriter

    structure = Structure.from_file(str(cif_path))
    all_attrs = np.array(signed_attrs)

    # Normalize to B-factor range [1, 99] symmetric around 50
    abs_max = max(np.max(np.abs(all_attrs)), 1e-8)
    b_factors = 50.0 + 49.0 * (all_attrs / abs_max)

    # Write base CIF then inject B-factor column
    writer = CifWriter(structure)
    cif_text = str(writer)

    lines = cif_text.split('\n')
    new_lines = []
    in_atom_block = False
    in_atom_data = False
    atom_site_columns = []
    atom_counter = 0

    for line in lines:
        if line.strip().startswith('_atom_site_'):
            in_atom_block = True
            atom_site_columns.append(line.strip())
            new_lines.append(line)
            continue

        if in_atom_block and not line.strip().startswith('_atom_site_'):
            if '_atom_site_B_iso_or_equiv' not in '\n'.join(atom_site_columns):
                new_lines.append('  _atom_site_B_iso_or_equiv')
            in_atom_block = False
            in_atom_data = True

        if (in_atom_data and
            not line.strip().startswith('_') and
            not line.strip().startswith('loop_') and
            not line.strip().startswith('#') and
            line.strip() and
            atom_counter < len(b_factors) and
            len(line.split()) >= 4):
            bf = b_factors[atom_counter]
            line = f'{line}  {bf:.2f}'
            atom_counter += 1
        elif in_atom_data and not line.strip():
            in_atom_data = False

        new_lines.append(line)

    Path(output_path).write_text('\n'.join(new_lines))
    return output_path


# =============================================================================
# XAI ANALYZER
# =============================================================================

class MineralXAIAnalyzer:
    """XAI Analyzer for mineral crystal structures."""

    def __init__(self, models, best_model, config, device, property_means):
        self.models = models
        self.best_model = best_model
        self.config = config
        self.device = device
        self.property_means = property_means

    def analyze_graph(self, data):
        """Analyze all properties for a single mineral graph."""
        n_nodes = data.x.shape[0]

        # Ensemble predictions (all models)
        ensemble_results = get_ensemble_prediction_all_properties(
            self.models, data, self.device, self.config.property_names)

        # XAI attributions (best model only)
        signed_attrs, magnitude_attrs, _ = substructure_masking_all_properties(
            self.best_model, data, self.device, self.config.property_names)

        # Decode elements
        elements = [get_element_from_features(data.x[i]) for i in range(n_nodes)]

        results = {}
        for prop in self.config.property_names:
            mean_pred = ensemble_results[prop]['mean_pred']
            cv = ensemble_results[prop]['cv']
            prop_mean = self.property_means.get(prop, 0.0)

            ratio, mean_attr, is_agreed, criterion = check_xai_agreement(
                signed_attrs[prop], mean_pred, prop_mean)
            scenario, desc = classify_scenario(cv, is_agreed)

            top_k_idx = np.argsort(magnitude_attrs[prop])[-TOP_K_NODES:][::-1]

            # Element-level aggregation
            elem_attrs = defaultdict(list)
            for i, elem in enumerate(elements):
                elem_attrs[elem].append(signed_attrs[prop][i])

            elem_summary = {}
            for elem, attrs in elem_attrs.items():
                elem_summary[elem] = {
                    'mean_attr': float(np.mean(attrs)),
                    'abs_mean': float(np.mean(np.abs(attrs))),
                    'count': len(attrs),
                    'is_metal': elem in METALS,
                }

            # Metal vs non-metal attribution fraction
            metal_attrs = [signed_attrs[prop][i] for i, e in enumerate(elements) if e in METALS]
            nonmetal_attrs = [signed_attrs[prop][i] for i, e in enumerate(elements) if e not in METALS]
            total_abs = np.sum(np.abs(signed_attrs[prop]))
            metal_frac = np.sum(np.abs(metal_attrs)) / total_abs if total_abs > 0 else 0.0

            results[prop] = {
                'prediction': float(mean_pred),
                'uncertainty': float(ensemble_results[prop]['std_pred']),
                'cv': float(cv),
                'agreement_ratio': float(ratio),
                'mean_attr': float(mean_attr),
                'is_agreed': is_agreed,
                'criterion_used': criterion,
                'scenario': scenario,
                'top_k_indices': top_k_idx.tolist(),
                'top_k_elements': [elements[i] for i in top_k_idx],
                'top_k_attrs': signed_attrs[prop][top_k_idx].tolist(),
                'all_signed_attrs': signed_attrs[prop].tolist(),
                'element_summary': elem_summary,
                'metal_attr_frac': float(metal_frac),
            }

        return {
            'n_atoms': n_nodes,
            'elements': elements,
            'properties': results,
        }

    def analyze_batch(self, graphs, meta_df, output_dir, cif_dir=None, export_cifs=False):
        """Analyze multiple mineral graphs."""
        logger.info(f"Analyzing {len(graphs)} minerals...")
        logger.info(f"Ensemble: {len(self.models)} models | XAI: best model only")

        results = []
        scenario_counts = defaultdict(lambda: defaultdict(int))
        errors = []

        for i, data in enumerate(tqdm(graphs, desc="XAI Analysis")):
            try:
                result = self.analyze_graph(data)

                # Add ID
                if meta_df is not None and i < len(meta_df):
                    result['material_id'] = meta_df.iloc[i].get('material_id', f'mineral_{i}')
                    result['formula'] = meta_df.iloc[i].get('formula', '')
                else:
                    result['material_id'] = f'mineral_{i}'
                    result['formula'] = ''

                for prop in self.config.property_names:
                    scenario_counts[prop][result['properties'][prop]['scenario']] += 1

                # Export colored CIF
                if export_cifs and cif_dir:
                    mat_id = result['material_id']
                    cif_path = os.path.join(cif_dir, f"{mat_id}.cif")
                    if os.path.exists(cif_path):
                        cif_out_dir = os.path.join(output_dir, 'colored_cifs')
                        os.makedirs(cif_out_dir, exist_ok=True)
                        for prop in self.config.property_names:
                            if result['properties'][prop]['scenario'] == 'A':
                                out_path = os.path.join(cif_out_dir, f"{mat_id}_{prop}.cif")
                                export_cif_with_bfactors(
                                    cif_path,
                                    result['properties'][prop]['all_signed_attrs'],
                                    out_path,
                                )

                results.append(result)

            except Exception as e:
                errors.append((i, str(e)))

        logger.info(f"Analyzed: {len(results)}, Errors: {len(errors)}")
        if errors:
            for idx, err in errors[:5]:
                logger.info(f"  Error {idx}: {err}")

        # Print scenario distribution
        self._print_summary(scenario_counts)

        # Save results
        if output_dir:
            self._save_results(results, scenario_counts, output_dir)

        return results

    def _print_summary(self, scenario_counts):
        logger.info("\n" + "="*60)
        logger.info("SCENARIO DISTRIBUTION")
        logger.info("="*60)
        for prop in self.config.property_names:
            counts = scenario_counts[prop]
            total = sum(counts.values())
            if total > 0:
                logger.info(f"\n{prop}:")
                for s in ['A', 'B', 'C', 'D']:
                    pct = counts[s] / total * 100
                    logger.info(f"  {s}: {counts[s]:4d} ({pct:5.1f}%)")

    def _save_results(self, results, scenario_counts, output_dir):
        os.makedirs(output_dir, exist_ok=True)

        # Per-property CSVs
        for prop in self.config.property_names:
            rows = []
            for r in results:
                pd_data = r['properties'][prop]
                rows.append({
                    'material_id': r['material_id'],
                    'formula': r['formula'],
                    'n_atoms': r['n_atoms'],
                    'prediction': pd_data['prediction'],
                    'uncertainty': pd_data['uncertainty'],
                    'cv': pd_data['cv'],
                    'agreement_ratio': pd_data['agreement_ratio'],
                    'scenario': pd_data['scenario'],
                    'metal_attr_frac': pd_data['metal_attr_frac'],
                    'top_elements': ','.join(pd_data['top_k_elements']),
                })
            df = pd.DataFrame(rows)
            df.to_csv(os.path.join(output_dir, f'xai_{prop}.csv'), index=False)

        # Detailed attributions JSON (for CIF export / notebooks)
        detailed = []
        for r in results:
            entry = {
                'material_id': r['material_id'],
                'formula': r['formula'],
                'elements': r['elements'],
                'n_atoms': r['n_atoms'],
            }
            for prop in self.config.property_names:
                pd_data = r['properties'][prop]
                entry[f'{prop}_scenario'] = pd_data['scenario']
                entry[f'{prop}_prediction'] = pd_data['prediction']
                entry[f'{prop}_attrs'] = pd_data['all_signed_attrs']
                entry[f'{prop}_element_summary'] = pd_data['element_summary']
            detailed.append(entry)

        with open(os.path.join(output_dir, 'xai_detailed.json'), 'w') as f:
            json.dump(detailed, f)

        # Summary
        summary = {
            'n_samples': len(results),
            'cv_threshold': CV_THRESHOLD,
            'agreement_threshold': AGREEMENT_THRESHOLD,
            'scenario_distribution': {
                prop: dict(counts) for prop, counts in scenario_counts.items()
            },
        }

        # Element-level design rules (aggregate across all minerals)
        for prop in self.config.property_names:
            elem_all = defaultdict(list)
            for r in results:
                if r['properties'][prop]['scenario'] == 'A':
                    for elem, info in r['properties'][prop]['element_summary'].items():
                        elem_all[elem].append(info['mean_attr'])

            if elem_all:
                summary[f'{prop}_element_rules'] = {
                    elem: {
                        'mean_attr': float(np.mean(vals)),
                        'std_attr': float(np.std(vals)),
                        'n_minerals': len(vals),
                        'is_metal': elem in METALS,
                    }
                    for elem, vals in elem_all.items()
                }

        with open(os.path.join(output_dir, 'xai_summary.json'), 'w') as f:
            json.dump(summary, f, indent=2)

        logger.info(f"Results saved to: {output_dir}")


# =============================================================================
# MAIN
# =============================================================================

def run_xai(config, top_k=5, export_cifs=False, target_property=None):
    graphs_path = os.path.join(config.processed_dir, 'mineral_graphs.pt')
    meta_path = os.path.join(config.processed_dir, 'mineral_meta.csv')
    ckpt_dir = os.path.join(config.output_dir, 'cv_results', 'checkpoints')

    graphs, meta_df = load_dataset(graphs_path, meta_path, config.property_names)
    _, _, test_graphs = get_data_splits(graphs, meta_df)

    node_feature_dim = graphs[0].x.shape[1]

    # Use test set
    test_mask = meta_df['group'] == 'test'
    test_meta = meta_df[test_mask].reset_index(drop=True)
    logger.info(f"Analyzing {len(test_graphs)} test minerals")

    # Load property means
    stats_path = config.property_stats_path
    property_stats = json.load(open(stats_path)) if os.path.exists(stats_path) else {}
    property_means = {prop: property_stats.get(prop, {}).get('mean', 0.0)
                     for prop in config.property_names}

    hp_path = os.path.join(config.output_dir, 'best_hyperparameters.json')
    hp = json.load(open(hp_path)) if os.path.exists(hp_path) else {}

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    models, best_model = load_ensemble_models(
        ckpt_dir, config, hp, device, node_feature_dim, top_k)

    analyzer = MineralXAIAnalyzer(models, best_model, config, device, property_means)

    xai_dir = os.path.join(config.output_dir, 'xai_results')
    results = analyzer.analyze_batch(
        test_graphs, test_meta, xai_dir,
        cif_dir=config.cif_dir, export_cifs=export_cifs,
    )

    return results


def main():
    parser = argparse.ArgumentParser(description='XAI for XtalTrust')
    parser.add_argument('--top_k', type=int, default=5)
    parser.add_argument('--export_cifs', action='store_true',
                        help='Export colored CIFs for Scenario A minerals')
    parser.add_argument('--target_property', type=str, default=None)
    parser.add_argument('--output_dir', type=str, default=None)
    args = parser.parse_args()

    config = get_config()
    if args.output_dir:
        config.output_dir = args.output_dir

    logger.info(f"XtalTrust XAI Analysis")
    logger.info(f"Properties: {config.property_names}")
    logger.info(f"Export CIFs: {args.export_cifs}")
    logger.info(f"Start: {datetime.now()}")

    run_xai(config, args.top_k, args.export_cifs, args.target_property)
    logger.info(f"End: {datetime.now()}")


if __name__ == '__main__':
    main()
