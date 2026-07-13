"""
jarvis_download.py - Fetch JARVIS-DFT structures for the external distribution-shift test.

JARVIS-DFT (NIST) is a DIFFERENT database from Materials Project, computed with the
OptB88vdW functional rather than MP's PBE. That cross-functional difference is a
feature: it is the direct analogue of the tmQMg* cross-DFT test in the TMC paper,
and it makes the reference-offset correction a principled step rather than a nuisance.
Data ships as static Figshare files via jarvis-tools, so there is no flaky live API
(the reason we moved off OQMD).

We restrict to the SAME element vocabulary / element-count / size window as the MP
training query, and keep near-hull entries (ehull <= 0.1 eV/atom).

RUN THIS LOCALLY (needs internet for the one-time Figshare download; jarvis-tools
caches it), then transfer data/ext_ood/cifs.zip + ext_id_prop.csv to the HPC.

Outputs (under --out_dir, default <mineral_root>/data/ext_ood):
    cifs/<jid>.cif
    cifs.zip
    ext_id_prop.csv   columns: material_id, formula, reduced_formula,
                      formation_energy_per_atom, band_gap, stability,
                      crystal_system, nsites, nelements, icsd
    download_meta.json

Usage:
    python jarvis_download.py                     # full dft_3d
    python jarvis_download.py --db dft_2d --max_structures 50   # quick smoke test
"""

import os
import sys
import json
import shutil
import argparse
import logging

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import MINERAL_ELEMENTS, NUM_ELEMENTS

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

VOCAB = set(MINERAL_ELEMENTS)


def _num(v):
    """JARVIS uses the string 'na' for missing values; coerce to float or None."""
    try:
        if v is None or (isinstance(v, str) and v.strip().lower() == 'na'):
            return None
        return float(v)
    except (TypeError, ValueError):
        return None


def main():
    parser = argparse.ArgumentParser(description='Download JARVIS-DFT structures for OOD test')
    parser.add_argument('--db', type=str, default='dft_3d',
                        help="jarvis figshare dataset key (default dft_3d; dft_2d for a fast smoke test)")
    parser.add_argument('--max_structures', type=int, default=0,
                        help='0 = keep all that pass filters; >0 caps the output (smoke test)')
    parser.add_argument('--max_sites', type=int, default=200)
    parser.add_argument('--min_sites', type=int, default=2)
    parser.add_argument('--stability_max', type=float, default=0.1,
                        help='Keep entries with JARVIS ehull <= this (eV/atom)')
    parser.add_argument('--out_dir', type=str, default=None)
    args = parser.parse_args()

    from jarvis.db.figshare import data as jarvis_data
    from jarvis.core.atoms import Atoms

    out_dir = args.out_dir or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'ext_ood')
    cif_dir = os.path.join(out_dir, 'cifs')
    os.makedirs(cif_dir, exist_ok=True)
    logger.info(f"JARVIS {args.db} | {NUM_ELEMENTS}-element vocab | out_dir={out_dir}")

    entries = jarvis_data(args.db)
    logger.info(f"Loaded {len(entries)} JARVIS entries; filtering...")

    rows = []
    n_vocab, n_nelem, n_size, n_hull, n_noef, n_build = 0, 0, 0, 0, 0, 0
    for e in entries:
        atoms_d = e.get('atoms')
        if not atoms_d:
            continue
        elements = atoms_d.get('elements', [])
        elem_set = set(elements)

        if not elem_set.issubset(VOCAB):
            n_vocab += 1
            continue
        nelements = len(elem_set)
        if not (2 <= nelements <= 6):
            n_nelem += 1
            continue
        nsites = len(elements)
        if not (args.min_sites <= nsites <= args.max_sites):
            n_size += 1
            continue

        ehull = _num(e.get('ehull'))
        if ehull is not None and ehull > args.stability_max:
            n_hull += 1
            continue
        ef = _num(e.get('formation_energy_peratom'))
        if ef is None:
            n_noef += 1
            continue
        gap = _num(e.get('optb88vdw_bandgap'))

        jid = e.get('jid')
        try:
            pmg = Atoms.from_dict(atoms_d).pymatgen_converter()
            cif_path = os.path.join(cif_dir, f"{jid}.cif")
            pmg.to(filename=cif_path)
        except Exception as ex:
            logger.warning(f"build/write failed for {jid}: {ex}")
            n_build += 1
            continue

        cs = str(e.get('crys', '')).lower()
        if cs not in ('triclinic', 'monoclinic', 'orthorhombic', 'tetragonal',
                      'trigonal', 'hexagonal', 'cubic'):
            cs = 'unknown'

        rows.append({
            'material_id': jid,
            'formula': e.get('formula', ''),
            'reduced_formula': pmg.composition.reduced_formula,
            'formation_energy_per_atom': ef,
            'band_gap': gap if gap is not None else float('nan'),
            'stability': ehull if ehull is not None else float('nan'),
            'crystal_system': cs,
            'nsites': nsites,
            'nelements': nelements,
            'icsd': e.get('icsd', ''),
        })
        if args.max_structures and len(rows) >= args.max_structures:
            break

    df = pd.DataFrame(rows)
    csv_path = os.path.join(out_dir, 'ext_id_prop.csv')
    df.to_csv(csv_path, index=False)
    logger.info(f"Kept {len(df)} | dropped: out-of-vocab={n_vocab}, nelements={n_nelem}, "
                f"size={n_size}, hull={n_hull}, no-Ef={n_noef}, build={n_build}")
    logger.info(f"Wrote {csv_path}")

    shutil.make_archive(os.path.join(out_dir, 'cifs'), 'zip', cif_dir)
    logger.info(f"Wrote {os.path.join(out_dir, 'cifs.zip')}")

    meta = {
        'source': f'JARVIS-DFT ({args.db})', 'functional': 'OptB88vdW',
        'n_elements_vocab': NUM_ELEMENTS, 'stability_max': args.stability_max,
        'size_window': [args.min_sites, args.max_sites], 'n_kept': int(len(df)),
        'band_gap_field': 'optb88vdw_bandgap',
        'ef_note': 'OptB88vdW formation energy uses different references than MP PBE; apply offset correction downstream',
        'bandgap_note': 'OptB88vdW gap (GGA-level, underestimates like PBE); cross-functional vs MP but same qualitative bias',
    }
    with open(os.path.join(out_dir, 'download_meta.json'), 'w') as f:
        json.dump(meta, f, indent=2)
    if len(df):
        logger.info(f"Ef range [{df.formation_energy_per_atom.min():.3f}, "
                    f"{df.formation_energy_per_atom.max():.3f}] eV/atom | "
                    f"metals (gap==0): {(df.band_gap == 0).sum()}")
        logger.info("NEXT: transfer cifs.zip + ext_id_prop.csv to HPC, then run ext_dedup.py")


if __name__ == '__main__':
    main()
