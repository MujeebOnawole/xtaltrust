"""
ext_eval.py - Apply the MP-trained ensemble to the disjoint external set (no retraining)
and test whether the trust framework enriches accuracy under distribution shift.

This is the trust-framework brick, the mineral analogue of the PoreGCN hMOF->CoRE
test. We do NOT retrain. We reuse the exact MP ensemble, graph construction, and
scenario logic. The headline output is an enrichment analysis, per property, under
two filters and two cutoff schemes:

  Filters:
    confidence-only : ensemble CV below cutoff            (axis 1)
    scenario-A      : CV below cutoff AND XAI agreement    (axes 1 + 2)

  Cutoff schemes:
    fixed     : CV<0.10, agreement>=0.70  (continuity with the CoRE/TMC papers)
    empirical : per-property percentiles calibrated on the MP test XAI outputs
                (CV 30th pct, agreement 70th pct; the TrustPGS-style calibration)

Reporting the two filters separately is deliberate: our in-distribution ordinal
analysis suggests consensus alone is the strong accuracy filter for band gap while
full Scenario A is not, and the OOD test is where that per-property axis decoupling
is confirmed or refuted.

Formation energy gets an additive reference-offset correction (median label-pred),
because the external set (e.g. JARVIS OptB88vdW) uses different DFT references than
MP PBE. Spearman is reported raw (offset-invariant) as the primary cross-database
accuracy measure. Band gap is reported without offset (it is floored at 0); the
cross-functional confound is flagged and rank/enrichment carry the interpretation.

Usage (GPU recommended; XAI masking is many forward passes per structure):
    python ext_eval.py --top_k 5
    python ext_eval.py --ext_dir /path/to/data/ext_ood --top_k 5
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
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import get_config
from build_data import build_crystal_graph
from xai import (
    load_ensemble_models,
    get_ensemble_prediction_all_properties,
    substructure_masking_all_properties,
    check_xai_agreement,
    CV_THRESHOLD, AGREEMENT_THRESHOLD,
)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Accuracy thresholds for the enrichment analysis (absolute error)
ERROR_THRESHOLDS = {
    'formation_energy_per_atom': [0.05, 0.10, 0.20],  # eV/atom
    'band_gap': [0.25, 0.50, 1.00],                   # eV
}
# Formation energy needs cross-DB reference alignment; band gap (floored at 0) does not
OFFSET_CORRECT = {'formation_energy_per_atom': True, 'band_gap': False}


def empirical_cutoffs(config):
    """CV 30th-pct and agreement 70th-pct per property from MP test XAI CSVs."""
    cuts = {}
    xai_dir = os.path.join(config.output_dir, 'xai_results')
    for prop in config.property_names:
        path = os.path.join(xai_dir, f'xai_{prop}.csv')
        if os.path.exists(path):
            df = pd.read_csv(path)
            cuts[prop] = {
                'cv_cut': float(np.percentile(df['cv'].dropna(), 30)),
                'agr_cut': float(np.percentile(df['agreement_ratio'].dropna(), 70)),
            }
        else:
            cuts[prop] = {'cv_cut': CV_THRESHOLD, 'agr_cut': AGREEMENT_THRESHOLD}
            logger.warning(f"No MP XAI csv for {prop}; empirical cutoffs default to fixed.")
    return cuts


def agreement_flag(agr_ratio, mean_attr, mean_pred, prop_mean, agr_cut):
    """Dual-criteria agreement with a tunable ratio cutoff (mirrors xai.check_xai_agreement)."""
    expected_positive = mean_pred > prop_mean
    crit1 = agr_ratio >= agr_cut
    crit2 = (mean_attr > 0) if expected_positive else (mean_attr < 0)
    return bool(crit1 or crit2)


def enrichment(err, subset_mask, tau):
    valid = ~np.isnan(err)
    base = float(np.mean(err[valid] <= tau)) if valid.sum() else float('nan')
    sm = subset_mask & valid
    prec = float(np.mean(err[sm] <= tau)) if sm.sum() else float('nan')
    ef = float(prec / base) if base and base > 0 else float('nan')
    return {'base_rate': base, 'precision': prec, 'enrichment_factor': ef, 'n_subset': int(sm.sum())}


def main():
    parser = argparse.ArgumentParser(description='External out-of-distribution trust evaluation')
    parser.add_argument('--ext_dir', type=str, default=None)
    parser.add_argument('--top_k', type=int, default=5)
    parser.add_argument('--radius', type=float, default=8.0)
    parser.add_argument('--max_neighbors', type=int, default=12)
    parser.add_argument('--output_dir', type=str, default=None)
    args = parser.parse_args()

    config = get_config()
    ext_dir = args.ext_dir or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'ext_ood')
    out_dir = args.output_dir or os.path.join(ext_dir, 'ood_results')
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    disjoint_df = pd.read_csv(os.path.join(ext_dir, 'ext_disjoint.csv'))
    logger.info(f"Disjoint external structures: {len(disjoint_df)}")

    stats = json.load(open(config.property_stats_path)) if os.path.exists(config.property_stats_path) else {}
    prop_means = {p: stats.get(p, {}).get('mean', 0.0) for p in config.property_names}
    emp = empirical_cutoffs(config)
    logger.info(f"Empirical cutoffs: {emp}")

    ckpt_dir = os.path.join(config.output_dir, 'cv_results', 'checkpoints')

    # Architecture must match the trained checkpoints. best_hyperparameters.json may
    # not have been transferred to HPC; the checkpoints always embed their own
    # 'hyperparameters', so source hidden_dim/num_conv_layers from a checkpoint and
    # only fall back to the json (then defaults). Rebuilding on stale defaults is the
    # silent 128/3-vs-256/4 state_dict mismatch this guards against.
    hp_path = os.path.join(config.output_dir, 'best_hyperparameters.json')
    hp = json.load(open(hp_path)) if os.path.exists(hp_path) else {}
    if 'hidden_dim' not in hp or 'num_conv_layers' not in hp:
        any_ckpt = sorted(glob.glob(os.path.join(ckpt_dir, '*.pt')))
        if not any_ckpt:
            raise FileNotFoundError(f"No checkpoints in {ckpt_dir}")
        ckpt_hp = torch.load(any_ckpt[0], map_location='cpu', weights_only=False).get('hyperparameters', {})
        if 'hidden_dim' not in ckpt_hp or 'num_conv_layers' not in ckpt_hp:
            raise RuntimeError(
                f"Checkpoint {os.path.basename(any_ckpt[0])} has no embedded hidden_dim/num_conv_layers; "
                "cannot reconstruct the model architecture. Transfer best_hyperparameters.json.")
        hp = {**ckpt_hp, **hp}  # json wins if present, checkpoint fills the gaps
        logger.info(f"Sourced architecture from checkpoint: "
                    f"hidden_dim={hp['hidden_dim']}, num_conv_layers={hp['num_conv_layers']}")

    ext_cif_dir = os.path.join(ext_dir, 'cifs')
    probe = None
    for _, r in disjoint_df.iterrows():
        try:
            probe = build_crystal_graph(os.path.join(ext_cif_dir, f"{r['material_id']}.cif"),
                                        r.get('crystal_system', 'unknown'), args.radius, args.max_neighbors)
            break
        except Exception:
            continue
    if probe is None:
        raise RuntimeError("Could not build any external graph; check CIFs.")
    node_feature_dim = probe.x.shape[1]

    models, best_model = load_ensemble_models(ckpt_dir, config, hp, device, node_feature_dim, args.top_k)

    rows = []
    for _, r in tqdm(disjoint_df.iterrows(), total=len(disjoint_df), desc="Ext eval"):
        mid = r['material_id']
        try:
            g = build_crystal_graph(os.path.join(ext_cif_dir, f"{mid}.cif"),
                                    r.get('crystal_system', 'unknown'), args.radius, args.max_neighbors)
        except Exception:
            continue

        ens = get_ensemble_prediction_all_properties(models, g, device, config.property_names)
        signed, _, _ = substructure_masking_all_properties(best_model, g, device, config.property_names)

        row = {'material_id': mid, 'formula': r.get('formula', ''),
               'novelty': r.get('novelty', ''), 'n_atoms': g.x.shape[0]}
        for prop in config.property_names:
            mean_pred = ens[prop]['mean_pred']
            agr_ratio, mean_attr, _, _ = check_xai_agreement(signed[prop], mean_pred, prop_means[prop])
            row[f'{prop}_pred'] = float(mean_pred)
            row[f'{prop}_std'] = float(ens[prop]['std_pred'])
            row[f'{prop}_cv'] = float(ens[prop]['cv'])
            row[f'{prop}_agr'] = float(agr_ratio)
            row[f'{prop}_mean_attr'] = float(mean_attr)
            row[f'{prop}_label'] = float(r.get(prop, np.nan))
        rows.append(row)

    pred_df = pd.DataFrame(rows)
    summary = {'n_evaluated': len(pred_df), 'per_property': {},
               'cutoffs': {'fixed': {'cv': CV_THRESHOLD, 'agr': AGREEMENT_THRESHOLD}, 'empirical': emp}}

    for prop in config.property_names:
        pred = pred_df[f'{prop}_pred'].values
        label = pred_df[f'{prop}_label'].values
        cv = pred_df[f'{prop}_cv'].values
        agr = pred_df[f'{prop}_agr'].values
        mean_attr = pred_df[f'{prop}_mean_attr'].values

        offset = 0.0
        if OFFSET_CORRECT.get(prop, False):
            valid = ~np.isnan(label) & ~np.isnan(pred)
            offset = float(np.median(label[valid] - pred[valid])) if valid.sum() else 0.0
        pred_corr = pred + offset
        err = np.abs(pred_corr - label)
        pred_df[f'{prop}_pred_corrected'] = pred_corr
        pred_df[f'{prop}_abs_err'] = err

        for scheme, cv_cut, agr_cut in [('fixed', CV_THRESHOLD, AGREEMENT_THRESHOLD),
                                        ('empirical', emp[prop]['cv_cut'], emp[prop]['agr_cut'])]:
            conf_mask = cv < cv_cut
            is_agreed = np.array([
                agreement_flag(agr[i], mean_attr[i], pred[i], prop_means[prop], agr_cut)
                for i in range(len(pred_df))
            ])
            scen = np.where(conf_mask & is_agreed, 'A',
                    np.where(conf_mask & ~is_agreed, 'B',
                     np.where(~conf_mask & is_agreed, 'C', 'D')))
            pred_df[f'{prop}_scenario_{scheme}'] = scen

        valid = ~np.isnan(label) & ~np.isnan(pred)
        conf_mask_e = (cv < emp[prop]['cv_cut'])
        scenA_e = (pred_df[f'{prop}_scenario_empirical'] == 'A').values

        def rho(mask):
            m = mask & valid
            return float(spearmanr(pred[m], label[m]).correlation) if m.sum() > 3 else float('nan')

        prop_summary = {
            'offset_applied': offset,
            'mae_corrected': float(np.mean(err[valid])) if valid.sum() else float('nan'),
            'spearman_all': rho(np.ones(len(pred_df), bool)),
            'spearman_confident': rho(conf_mask_e),
            'spearman_scenarioA': rho(scenA_e),
            'enrichment': {'fixed': {}, 'empirical': {}},
        }

        for scheme, cv_cut, agr_cut in [('fixed', CV_THRESHOLD, AGREEMENT_THRESHOLD),
                                        ('empirical', emp[prop]['cv_cut'], emp[prop]['agr_cut'])]:
            conf_mask = (cv < cv_cut)
            scenA_mask = (pred_df[f'{prop}_scenario_{scheme}'] == 'A').values
            for tau in ERROR_THRESHOLDS[prop]:
                prop_summary['enrichment'][scheme][f'tau={tau}'] = {
                    'confidence_only': enrichment(err, conf_mask, tau),
                    'scenario_A': enrichment(err, scenA_mask, tau),
                }
        summary['per_property'][prop] = prop_summary

    pred_df.to_csv(os.path.join(out_dir, 'ext_predictions.csv'), index=False)
    with open(os.path.join(out_dir, 'ext_enrichment.json'), 'w') as f:
        json.dump(summary, f, indent=2)

    logger.info("\n" + "=" * 74)
    logger.info("EXTERNAL OUT-OF-DISTRIBUTION ENRICHMENT (empirical cutoffs)")
    logger.info("=" * 74)
    for prop in config.property_names:
        ps = summary['per_property'][prop]
        tau0 = ERROR_THRESHOLDS[prop][0]
        e = ps['enrichment']['empirical'][f'tau={tau0}']
        logger.info(f"\n{prop} (offset={ps['offset_applied']:+.3f}, corrected MAE={ps['mae_corrected']:.4f})")
        logger.info(f"  Spearman  all={ps['spearman_all']:.3f}  "
                    f"confident={ps['spearman_confident']:.3f}  scenarioA={ps['spearman_scenarioA']:.3f}")
        logger.info(f"  EF@{tau0}: confidence-only={e['confidence_only']['enrichment_factor']:.2f} "
                    f"(n={e['confidence_only']['n_subset']})  "
                    f"scenarioA={e['scenario_A']['enrichment_factor']:.2f} "
                    f"(n={e['scenario_A']['n_subset']})")
    logger.info("\nEF>1 means the trust filter selects a more accurate subset than the base rate.")
    logger.info(f"Saved: {os.path.join(out_dir, 'ext_predictions.csv')}")
    logger.info(f"Saved: {os.path.join(out_dir, 'ext_enrichment.json')}")


if __name__ == '__main__':
    main()
