"""
download_data.py - Download mineral structures from Materials Project REST API

Uses the REST API directly (no mp-api dependency) to avoid version conflicts.
Queries for stable/near-stable inorganic crystals with common mineral-forming
elements. Saves CIF files + id_prop.csv + property_stats.json.

Usage:
    python download_data.py --api_key YOUR_KEY
    python download_data.py --api_key_file path/to/key.txt --max_structures 5000
"""

import os
import json
import argparse
import time
import numpy as np
import pandas as pd
from collections import Counter
from tqdm import tqdm

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# Materials Project API v2 base URL
MP_API_BASE = "https://api.materialsproject.org"


def query_materials_project(api_key, e_above_hull_max=0.1, max_sites=200,
                           chunk_size=1000):
    """
    Query Materials Project REST API for stable mineral structures.

    Uses pagination to download all matching materials.
    """
    import requests

    headers = {"X-API-KEY": api_key}

    # Build query: stable/near-stable, 2-6 elements, ordered structures
    params = {
        "energy_above_hull_max": e_above_hull_max,
        "nsites_max": max_sites,
        "nsites_min": 2,
        "nelements_min": 2,
        "nelements_max": 6,
        "_fields": "material_id,formula_pretty,formation_energy_per_atom,band_gap,energy_above_hull,nsites,nelements,symmetry,structure",
        "_limit": chunk_size,
        "_skip": 0,
    }

    all_docs = []
    print(f"Querying Materials Project API (e_above_hull <= {e_above_hull_max} eV/atom)...")

    while True:
        resp = requests.get(
            f"{MP_API_BASE}/materials/summary/",
            headers=headers,
            params=params,
            timeout=120,
        )

        if resp.status_code != 200:
            print(f"API error {resp.status_code}: {resp.text[:500]}")
            break

        data = resp.json()
        docs = data.get("data", [])

        if not docs:
            break

        all_docs.extend(docs)
        print(f"  Fetched {len(all_docs)} structures so far...")

        # Check if more pages
        if len(docs) < chunk_size:
            break

        params["_skip"] += chunk_size
        time.sleep(0.5)  # rate limit courtesy

    print(f"Total API results: {len(all_docs)}")
    return all_docs


def download_cif(api_key, material_id, output_path):
    """Download CIF for a single material via REST API."""
    import requests

    headers = {"X-API-KEY": api_key}
    url = f"{MP_API_BASE}/materials/summary/{material_id}"
    params = {"fields": "structure"}

    resp = requests.get(url, headers=headers, params=params, timeout=30)
    if resp.status_code != 200:
        return False

    data = resp.json()
    structure_dict = data.get("data", [{}])[0].get("structure") if isinstance(data.get("data"), list) else data.get("data", {}).get("structure")

    if not structure_dict:
        return False

    from pymatgen.core import Structure
    structure = Structure.from_dict(structure_dict)
    structure.to(filename=str(output_path))
    return True


def download_minerals(api_key, max_structures=5000, e_above_hull_max=0.1,
                      max_sites=200):
    """
    Download mineral structures from Materials Project.
    """
    from config import ELEMENT_TO_IDX

    data_dir = os.path.join(SCRIPT_DIR, "data")
    cif_dir = os.path.join(data_dir, "cifs")
    os.makedirs(cif_dir, exist_ok=True)

    # Query API
    docs = query_materials_project(api_key, e_above_hull_max, max_sites)

    if not docs:
        print("No structures returned. Check API key and parameters.")
        return None

    # Sort: on-hull first, then by size
    docs.sort(key=lambda d: (d.get('energy_above_hull', 999), d.get('nsites', 999)))

    if len(docs) > max_structures:
        docs = docs[:max_structures]
        print(f"Trimmed to {max_structures} structures")

    # Process and save CIFs
    records = []
    saved = 0
    skipped = 0

    for doc in tqdm(docs, desc="Processing structures"):
        mp_id = doc.get('material_id', '')
        if not mp_id:
            skipped += 1
            continue

        # Get structure dict
        structure_dict = doc.get('structure')
        if not structure_dict:
            skipped += 1
            continue

        try:
            from pymatgen.core import Structure
            structure = Structure.from_dict(structure_dict)
        except Exception:
            skipped += 1
            continue

        # Check elements are in our vocab
        elements = set(str(sp) for sp in structure.species)
        if not all(e in ELEMENT_TO_IDX for e in elements):
            skipped += 1
            continue

        # Skip disordered structures
        if any(not site.is_ordered for site in structure):
            skipped += 1
            continue

        # Save CIF
        cif_path = os.path.join(cif_dir, f"{mp_id}.cif")
        try:
            structure.to(filename=cif_path)
        except Exception:
            skipped += 1
            continue

        # Extract crystal system
        crystal_system = "unknown"
        sym = doc.get('symmetry', {})
        if sym:
            cs = sym.get('crystal_system', 'unknown')
            crystal_system = cs.lower() if isinstance(cs, str) else str(cs).lower()

        records.append({
            'material_id': mp_id,
            'formula': doc.get('formula_pretty', ''),
            'formation_energy_per_atom': doc.get('formation_energy_per_atom', float('nan')),
            'band_gap': doc.get('band_gap', float('nan')),
            'e_above_hull': doc.get('energy_above_hull', float('nan')),
            'nsites': doc.get('nsites', 0),
            'nelements': doc.get('nelements', 0),
            'crystal_system': crystal_system,
        })
        saved += 1

    print(f"\nSaved: {saved}, Skipped: {skipped}")

    if not records:
        print("No valid structures found!")
        return None

    # Save id_prop.csv
    df = pd.DataFrame(records)
    id_prop_path = os.path.join(data_dir, "id_prop.csv")
    df.to_csv(id_prop_path, index=False)
    print(f"Saved {id_prop_path} ({len(df)} rows)")

    # Property statistics
    stats = {}
    for prop in ['formation_energy_per_atom', 'band_gap', 'e_above_hull']:
        vals = df[prop].dropna().values
        if len(vals) > 0:
            stats[prop] = {
                'mean': float(np.mean(vals)),
                'std': float(np.std(vals)),
                'min': float(np.min(vals)),
                'max': float(np.max(vals)),
                'median': float(np.median(vals)),
                'count': int(len(vals)),
            }
            print(f"  {prop}: mean={stats[prop]['mean']:.4f}, std={stats[prop]['std']:.4f}, "
                  f"range=[{stats[prop]['min']:.4f}, {stats[prop]['max']:.4f}]")

    stats_path = os.path.join(data_dir, "property_stats.json")
    with open(stats_path, 'w') as f:
        json.dump(stats, f, indent=2)
    print(f"Saved {stats_path}")

    # Crystal system breakdown
    print(f"\nCrystal system breakdown:")
    for cs, count in df['crystal_system'].value_counts().items():
        print(f"  {cs}: {count} ({count/len(df)*100:.1f}%)")

    # Element frequency (from saved CIFs)
    elem_counts = Counter()
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Counting elements"):
        cif_path = os.path.join(cif_dir, f"{row['material_id']}.cif")
        if os.path.exists(cif_path):
            from pymatgen.core import Structure
            try:
                struct = Structure.from_file(cif_path)
                for site in struct:
                    elem_counts[str(site.specie)] += 1
            except Exception:
                pass

    print(f"\nTop 20 elements by occurrence:")
    for elem, count in elem_counts.most_common(20):
        print(f"  {elem}: {count}")

    # Check showcase minerals
    showcase = {
        'FeS2': 'Pyrite (AMD)',
        'CaCO3': 'Calcite (neutralization)',
        'SiO2': 'Quartz (gangue)',
        'CePO4': 'Monazite (REE)',
        'CuFeS2': 'Chalcopyrite (Cu ore)',
        'PbS': 'Galena (Pb ore)',
        'NaCl': 'Halite (ionic reference)',
        'Fe2O3': 'Hematite (Fe ore)',
        'Al2O3': 'Corundum (Al ore)',
        'TiO2': 'Rutile (Ti ore)',
        'ZnS': 'Sphalerite (Zn ore)',
    }
    print(f"\nShowcase minerals found:")
    for formula, name in showcase.items():
        matches = df[df['formula'] == formula]
        if len(matches) > 0:
            row = matches.iloc[0]
            print(f"  {name} ({formula}): {row['material_id']}, "
                  f"Ef={row['formation_energy_per_atom']:.3f}, "
                  f"Eg={row['band_gap']:.3f}, "
                  f"Ehull={row['e_above_hull']:.4f}")
        else:
            print(f"  {name} ({formula}): NOT FOUND")

    return df


def main():
    parser = argparse.ArgumentParser(description="Download mineral structures from Materials Project")
    parser.add_argument('--api_key', type=str, default=None,
                        help='Materials Project API key')
    parser.add_argument('--api_key_file', type=str, default=None,
                        help='Path to file containing API key')
    parser.add_argument('--max_structures', type=int, default=5000)
    parser.add_argument('--e_above_hull_max', type=float, default=0.1)
    parser.add_argument('--max_sites', type=int, default=200)
    args = parser.parse_args()

    # Get API key
    api_key = args.api_key or os.environ.get('MP_API_KEY')

    if not api_key and args.api_key_file:
        with open(args.api_key_file) as f:
            api_key = f.readline().strip()

    if not api_key:
        # Try default location
        default_key_file = os.path.join(os.path.dirname(SCRIPT_DIR), 'materials_project_api_key.txt')
        if os.path.exists(default_key_file):
            with open(default_key_file) as f:
                api_key = f.readline().strip()

    if not api_key:
        print("ERROR: No API key. Use --api_key, --api_key_file, or set MP_API_KEY env var")
        return

    download_minerals(
        api_key=api_key,
        max_structures=args.max_structures,
        e_above_hull_max=args.e_above_hull_max,
        max_sites=args.max_sites,
    )


if __name__ == '__main__':
    main()
