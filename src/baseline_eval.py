"""
baseline_eval.py - Evaluate pre-trained MEGNet, M3GNet, and ALIGNN on the XtalTrust test set.

Loads the same 705 test structures (by 'group'=='test' in mineral_meta.csv),
runs pre-trained models, and compares against ground truth and RGCN results.

Usage:
    python baseline_eval.py
    python baseline_eval.py --models megnet m3gnet alignn
    python baseline_eval.py --models megnet  # run only one
"""

import os
import json
import argparse
import warnings
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def load_test_set(data_dir):
    """Load test set metadata and ground truth."""
    meta_path = os.path.join(data_dir, "processed", "mineral_meta.csv")
    id_prop_path = os.path.join(data_dir, "id_prop.csv")

    meta_df = pd.read_csv(meta_path)
    id_prop_df = pd.read_csv(id_prop_path)

    # Get test indices
    test_mask = meta_df['group'] == 'test'
    test_meta = meta_df[test_mask].reset_index(drop=True)

    logger.info(f"Test set: {len(test_meta)} structures")

    # Get material_ids for test set
    test_ids = test_meta['material_id'].tolist()

    # Get ground truth from id_prop
    gt_df = id_prop_df[id_prop_df['material_id'].isin(test_ids)].copy()
    gt_df = gt_df.set_index('material_id').loc[test_ids].reset_index()

    return test_meta, gt_df


def load_structure_from_cif(cif_path):
    """Load pymatgen Structure from CIF file."""
    from pymatgen.core import Structure
    return Structure.from_file(cif_path)


def eval_megnet_eform(test_meta, cif_dir):
    """Evaluate pre-trained MEGNet formation energy model."""
    import matgl

    logger.info("Loading MEGNet formation energy model...")
    model = matgl.load_model("MEGNet-MP-2018.6.1-Eform")

    predictions = []
    errors = []
    for _, row in test_meta.iterrows():
        mid = row['material_id']
        cif_path = os.path.join(cif_dir, f"{mid}.cif")
        try:
            struct = load_structure_from_cif(cif_path)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                pred = model.predict_structure(struct)
            predictions.append(float(pred))
        except Exception as e:
            logger.warning(f"MEGNet Eform failed for {mid}: {e}")
            predictions.append(np.nan)
            errors.append(mid)

    if errors:
        logger.warning(f"MEGNet Eform: {len(errors)} failures out of {len(test_meta)}")
    return predictions


def eval_megnet_bgap(test_meta, cif_dir):
    """Evaluate pre-trained MEGNet band gap model (multi-fidelity, PBE)."""
    import torch
    import matgl

    logger.info("Loading MEGNet band gap model (multi-fidelity, PBE index=0)...")
    model = matgl.load_model("MEGNet-MP-2019.4.1-BandGap-mfi")
    # PBE = index 0 in multi-fidelity model
    pbe_attr = torch.tensor([0])

    predictions = []
    errors = []
    for _, row in test_meta.iterrows():
        mid = row['material_id']
        cif_path = os.path.join(cif_dir, f"{mid}.cif")
        try:
            struct = load_structure_from_cif(cif_path)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                pred = model.predict_structure(structure=struct, state_attr=pbe_attr)
            predictions.append(float(pred))
        except Exception as e:
            logger.warning(f"MEGNet BandGap failed for {mid}: {e}")
            predictions.append(np.nan)
            errors.append(mid)

    if errors:
        logger.warning(f"MEGNet BandGap: {len(errors)} failures out of {len(test_meta)}")
    return predictions


def eval_m3gnet_eform(test_meta, cif_dir):
    """Evaluate pre-trained M3GNet formation energy model."""
    import matgl

    logger.info("Loading M3GNet formation energy model...")
    model = matgl.load_model("M3GNet-MP-2018.6.1-Eform")

    predictions = []
    errors = []
    for _, row in test_meta.iterrows():
        mid = row['material_id']
        cif_path = os.path.join(cif_dir, f"{mid}.cif")
        try:
            struct = load_structure_from_cif(cif_path)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                pred = model.predict_structure(struct)
            predictions.append(float(pred))
        except Exception as e:
            logger.warning(f"M3GNet Eform failed for {mid}: {e}")
            predictions.append(np.nan)
            errors.append(mid)

    if errors:
        logger.warning(f"M3GNet Eform: {len(errors)} failures out of {len(test_meta)}")
    return predictions


def compute_metrics(y_true, y_pred, label=""):
    """Compute MAE, RMSE, R2 ignoring NaN predictions."""
    mask = ~(np.isnan(y_true) | np.isnan(y_pred))
    n_valid = mask.sum()
    if n_valid < 2:
        logger.warning(f"{label}: Only {n_valid} valid predictions, skipping metrics")
        return {"mae": np.nan, "rmse": np.nan, "r2": np.nan, "n_valid": int(n_valid)}

    yt, yp = np.array(y_true)[mask], np.array(y_pred)[mask]
    mae = mean_absolute_error(yt, yp)
    rmse = np.sqrt(mean_squared_error(yt, yp))
    r2 = r2_score(yt, yp)
    return {"mae": float(mae), "rmse": float(rmse), "r2": float(r2), "n_valid": int(n_valid)}


def main():
    parser = argparse.ArgumentParser(description="Baseline evaluation with pre-trained models")
    parser.add_argument("--models", nargs="+", default=["megnet", "m3gnet"],
                        choices=["megnet", "m3gnet"],
                        help="Which baseline models to evaluate")
    parser.add_argument("--data_dir", default=os.path.join(SCRIPT_DIR, "data"))
    parser.add_argument("--cif_dir", default=os.path.join(SCRIPT_DIR, "data", "cifs"))
    parser.add_argument("--output_dir", default=os.path.join(SCRIPT_DIR, "results", "baselines"))
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Load test set
    test_meta, gt_df = load_test_set(args.data_dir)
    gt_eform = gt_df['formation_energy_per_atom'].values
    gt_bgap = gt_df['band_gap'].values

    # RGCN results for comparison table
    rgcn_results = {
        "formation_energy_per_atom": {"mae": 0.0729, "rmse": 0.1035, "r2": 0.989},
        "band_gap": {"mae": 0.3149, "rmse": 0.5896, "r2": 0.871},
    }

    all_results = {"mineral_rgcn": rgcn_results}
    all_predictions = {"material_id": gt_df['material_id'].tolist(),
                       "true_eform": gt_eform.tolist(),
                       "true_bgap": gt_bgap.tolist()}

    # --- MEGNet ---
    if "megnet" in args.models:
        try:
            logger.info("\n" + "=" * 60)
            logger.info("EVALUATING: MEGNet (pre-trained on full Materials Project)")
            logger.info("=" * 60)

            preds_eform = eval_megnet_eform(test_meta, args.cif_dir)
            preds_bgap = eval_megnet_bgap(test_meta, args.cif_dir)

            megnet_results = {
                "formation_energy_per_atom": compute_metrics(gt_eform, preds_eform, "MEGNet-Eform"),
                "band_gap": compute_metrics(gt_bgap, preds_bgap, "MEGNet-BandGap"),
            }
            all_results["megnet_pretrained"] = megnet_results
            all_predictions["megnet_eform"] = preds_eform
            all_predictions["megnet_bgap"] = preds_bgap

            logger.info(f"MEGNet Eform: MAE={megnet_results['formation_energy_per_atom']['mae']:.4f}, "
                         f"R2={megnet_results['formation_energy_per_atom']['r2']:.3f}")
            logger.info(f"MEGNet BandGap: MAE={megnet_results['band_gap']['mae']:.4f}, "
                         f"R2={megnet_results['band_gap']['r2']:.3f}")
        except Exception as e:
            logger.error(f"MEGNet evaluation failed: {e}")

    # --- M3GNet ---
    if "m3gnet" in args.models:
        try:
            logger.info("\n" + "=" * 60)
            logger.info("EVALUATING: M3GNet (pre-trained on full Materials Project)")
            logger.info("=" * 60)

            preds_eform = eval_m3gnet_eform(test_meta, args.cif_dir)

            m3gnet_results = {
                "formation_energy_per_atom": compute_metrics(gt_eform, preds_eform, "M3GNet-Eform"),
            }
            all_results["m3gnet_pretrained"] = m3gnet_results
            all_predictions["m3gnet_eform"] = preds_eform

            logger.info(f"M3GNet Eform: MAE={m3gnet_results['formation_energy_per_atom']['mae']:.4f}, "
                         f"R2={m3gnet_results['formation_energy_per_atom']['r2']:.3f}")
        except Exception as e:
            logger.error(f"M3GNet evaluation failed: {e}")


    # --- Save results ---
    results_path = os.path.join(args.output_dir, "baseline_comparison.json")
    with open(results_path, 'w') as f:
        json.dump(all_results, f, indent=2)
    logger.info(f"\nResults saved: {results_path}")

    # Save predictions for parity plots
    pred_df = pd.DataFrame(all_predictions)
    pred_path = os.path.join(args.output_dir, "baseline_predictions.csv")
    pred_df.to_csv(pred_path, index=False)
    logger.info(f"Predictions saved: {pred_path}")

    # --- Print comparison table ---
    logger.info("\n" + "=" * 80)
    logger.info("COMPARISON TABLE: Formation Energy per Atom (eV/atom)")
    logger.info("=" * 80)
    logger.info(f"{'Model':<30} {'Training Data':<20} {'MAE':>8} {'RMSE':>8} {'R2':>8} {'N':>6}")
    logger.info("-" * 80)

    for model_name, results in all_results.items():
        if "formation_energy_per_atom" in results:
            r = results["formation_energy_per_atom"]
            if model_name == "mineral_rgcn":
                train_data = "7,041 minerals"
            else:
                train_data = "Full MP (~130K)"
            n = r.get('n_valid', 705)
            logger.info(f"{model_name:<30} {train_data:<20} {r['mae']:>8.4f} {r['rmse']:>8.4f} {r['r2']:>8.3f} {n:>6}")

    logger.info("\n" + "=" * 80)
    logger.info("COMPARISON TABLE: Band Gap (eV)")
    logger.info("=" * 80)
    logger.info(f"{'Model':<30} {'Training Data':<20} {'MAE':>8} {'RMSE':>8} {'R2':>8} {'N':>6}")
    logger.info("-" * 80)

    for model_name, results in all_results.items():
        if "band_gap" in results:
            r = results["band_gap"]
            if model_name == "mineral_rgcn":
                train_data = "7,041 minerals"
            else:
                train_data = "Full MP (~130K)"
            n = r.get('n_valid', 705)
            logger.info(f"{model_name:<30} {train_data:<20} {r['mae']:>8.4f} {r['rmse']:>8.4f} {r['r2']:>8.3f} {n:>6}")

    logger.info("\n" + "=" * 80)
    logger.info("NOTE: Pre-trained MEGNet/M3GNet were trained on full Materials Project (~130K).")
    logger.info("XtalTrust trained on only 7,041 structures (19x less data).")
    logger.info("=" * 80)


if __name__ == "__main__":
    main()
