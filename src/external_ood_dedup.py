"""
ext_dedup.py - Remove external-dataset entries that duplicate any Materials Project structure.

This is the single most important guard for the OOD claim. JARVIS-DFT and MP both
ingest ICSD structures, so a naive "external" set is heavily contaminated. Our own
taste paper found 80% of an "external" set were exact training matches; we do not
repeat that mistake. We drop every external entry that matches an MP structure (by
reduced formula prefilter, then pymatgen StructureMatcher), and report the residual
same-composition overlap so the disjoint set's novelty is stated honestly.

Compares against ALL MP structures in mineral_meta.csv (train+val+test), so nothing
the model could have seen leaks into the external set.

Outputs (under --ext_dir, default <mineral_root>/data/ext_ood):
    ext_disjoint.csv    the OOD evaluation set (subset of ext_id_prop.csv)
    dedup_report.json   counts + novelty statistics

Usage (CPU; runnable locally or on HPC):
    python ext_dedup.py
    python ext_dedup.py --ext_dir /path/to/data/ext_ood
"""

import os
import sys
import json
import argparse
import logging
from collections import defaultdict

import pandas as pd
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import get_config

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def load_structure(cif_path):
    from pymatgen.core import Structure
    try:
        return Structure.from_file(cif_path)
    except Exception:
        return None


def main():
    parser = argparse.ArgumentParser(description='Deduplicate external dataset against Materials Project')
    parser.add_argument('--ext_dir', type=str, default=None)
    parser.add_argument('--ltol', type=float, default=0.2)
    parser.add_argument('--stol', type=float, default=0.3)
    parser.add_argument('--angle_tol', type=float, default=5.0)
    args = parser.parse_args()

    from pymatgen.analysis.structure_matcher import StructureMatcher

    config = get_config()
    ext_dir = args.ext_dir or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'ext_ood')
    ext_cif_dir = os.path.join(ext_dir, 'cifs')
    ext_df = pd.read_csv(os.path.join(ext_dir, 'ext_id_prop.csv'))
    logger.info(f"External entries: {len(ext_df)}")

    # Locate the MP reference CIFs. If data/cifs/ is empty but data/cifs.zip exists,
    # unzip it. A missing MP reference set would silently make every external entry
    # look "novel", so we check up front and fail loudly below if nothing loads.
    import glob
    import zipfile
    n_cif_files = len(glob.glob(os.path.join(config.cif_dir, '*.cif')))
    if n_cif_files == 0:
        zip_path = os.path.join(config.data_dir, 'cifs.zip')
        if os.path.exists(zip_path):
            logger.warning(f"No CIFs in {config.cif_dir}; unzipping {zip_path} ...")
            os.makedirs(config.cif_dir, exist_ok=True)
            with zipfile.ZipFile(zip_path) as z:
                z.extractall(config.cif_dir)
            n_cif_files = len(glob.glob(os.path.join(config.cif_dir, '*.cif')))
    logger.info(f"MP CIF files present in {config.cif_dir}: {n_cif_files}")

    # Index MP structures by reduced formula (train+val+test = everything the model touched)
    meta_df = pd.read_csv(os.path.join(config.processed_dir, 'mineral_meta.csv'))
    mp_by_formula = defaultdict(list)
    mp_loaded = 0
    logger.info(f"Loading {len(meta_df)} MP structures and indexing by reduced formula...")
    for _, row in tqdm(meta_df.iterrows(), total=len(meta_df)):
        mid = row['material_id']
        s = load_structure(os.path.join(config.cif_dir, f"{mid}.cif"))
        if s is None:
            continue
        mp_by_formula[s.composition.reduced_formula].append((mid, s))
        mp_loaded += 1
    logger.info(f"Indexed {mp_loaded} MP structures across {len(mp_by_formula)} reduced formulas")

    # Fail loudly rather than emit a bogus "100% novel" disjoint set.
    if mp_loaded == 0:
        raise SystemExit(
            f"ABORT: MP reference set is EMPTY (0 of {len(meta_df)} structures loaded from "
            f"{config.cif_dir}). Every external entry would be falsely labelled 'novel'. "
            f"Fix: ensure the Materials Project CIFs are unzipped at {config.cif_dir} "
            f"(e.g. `unzip data/cifs.zip -d data/cifs/`) and that mineral_meta.csv "
            f"'material_id' values match the CIF filenames (<material_id>.cif).")
    if mp_loaded < 0.5 * len(meta_df):
        logger.warning(f"Only {mp_loaded}/{len(meta_df)} MP structures loaded (<50%). "
                       f"Dedup may under-remove; check for missing CIFs before trusting the result.")

    matcher = StructureMatcher(ltol=args.ltol, stol=args.stol, angle_tol=args.angle_tol,
                               primitive_cell=True, scale=True, attempt_supercell=True)

    disjoint_rows = []
    n_exact, n_same_comp_diff_struct, n_novel_comp, n_unreadable = 0, 0, 0, 0

    logger.info("Matching external structures against MP (within-composition only)...")
    for _, row in tqdm(ext_df.iterrows(), total=len(ext_df)):
        s = load_structure(os.path.join(ext_cif_dir, f"{row['material_id']}.cif"))
        if s is None:
            n_unreadable += 1
            continue
        mp_candidates = mp_by_formula.get(s.composition.reduced_formula, [])

        if not mp_candidates:
            n_novel_comp += 1
            disjoint_rows.append({**row.to_dict(), 'novelty': 'novel_composition'})
            continue

        if any(matcher.fit(s, mp_s) for _, mp_s in mp_candidates):
            n_exact += 1  # same structure as an MP entry -> drop
        else:
            n_same_comp_diff_struct += 1  # novel polymorph of an MP composition -> keep, flag
            disjoint_rows.append({**row.to_dict(), 'novelty': 'same_composition_diff_structure'})

    disjoint_df = pd.DataFrame(disjoint_rows)
    out_csv = os.path.join(ext_dir, 'ext_disjoint.csv')
    disjoint_df.to_csv(out_csv, index=False)

    n_total = len(ext_df)
    n_disjoint = len(disjoint_df)
    report = {
        'n_external_total': int(n_total),
        'n_mp_reference': int(mp_loaded),
        'n_unreadable': int(n_unreadable),
        'n_structure_duplicates_removed': int(n_exact),
        'n_disjoint_kept': int(n_disjoint),
        'n_disjoint_novel_composition': int(n_novel_comp),
        'n_disjoint_same_composition_diff_structure': int(n_same_comp_diff_struct),
        'frac_removed': float(n_exact / n_total) if n_total else 0.0,
        'frac_disjoint': float(n_disjoint / n_total) if n_total else 0.0,
        'matcher': {'ltol': args.ltol, 'stol': args.stol, 'angle_tol': args.angle_tol,
                    'primitive_cell': True, 'attempt_supercell': True},
        'note': ('Disjoint set = structures with no StructureMatcher hit in MP. '
                 '"novel_composition" entries carry a reduced formula absent from MP '
                 'and are the strongest OOD cases; "same_composition_diff_structure" '
                 'are novel polymorphs of MP compositions.'),
    }
    with open(os.path.join(ext_dir, 'dedup_report.json'), 'w') as f:
        json.dump(report, f, indent=2)

    logger.info("\n" + "=" * 60)
    logger.info("DEDUP REPORT")
    logger.info("=" * 60)
    logger.info(f"External total:                 {n_total}")
    logger.info(f"Structure duplicates removed:   {n_exact} ({report['frac_removed']*100:.1f}%)")
    logger.info(f"Disjoint kept:                  {n_disjoint} ({report['frac_disjoint']*100:.1f}%)")
    logger.info(f"  - novel composition:          {n_novel_comp}")
    logger.info(f"  - novel polymorph:            {n_same_comp_diff_struct}")
    logger.info(f"Wrote {out_csv}")
    logger.info("NEXT: run ext_eval.py")


if __name__ == '__main__':
    main()
