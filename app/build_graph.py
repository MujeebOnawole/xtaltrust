"""
build_graph.py - Convert a single CIF file to a PyG graph for inference

Extracts 100-dim node features and 4-typed edges from crystal structure.
"""

import numpy as np
import torch
from torch_geometric.data import Data

from config import (
    MINERAL_ELEMENTS, ELEMENT_TO_IDX, NUM_ELEMENTS,
    PAULING_EN, METALS, CRYSTAL_SYSTEM_TO_IDX,
    NODE_FEATURE_DIM, classify_bond_type,
)

# ============================================================================
# Elemental property dictionaries
# ============================================================================

ATOMIC_NUMBER = {elem: i+1 for i, elem in enumerate([
    'H','He','Li','Be','B','C','N','O','F','Ne','Na','Mg','Al','Si','P','S','Cl','Ar',
    'K','Ca','Sc','Ti','V','Cr','Mn','Fe','Co','Ni','Cu','Zn','Ga','Ge','As','Se','Br','Kr',
    'Rb','Sr','Y','Zr','Nb','Mo','Tc','Ru','Rh','Pd','Ag','Cd','In','Sn','Sb','Te','I','Xe',
    'Cs','Ba','La','Ce','Pr','Nd','Pm','Sm','Eu','Gd','Tb','Dy','Ho','Er','Tm','Yb','Lu',
    'Hf','Ta','W','Re','Os','Ir','Pt','Au','Hg','Tl','Pb','Bi','Po','At','Rn',
    'Fr','Ra','Ac','Th','Pa','U',
])}

ATOMIC_RADIUS = {
    'H': 0.31, 'Li': 1.28, 'Be': 0.96, 'B': 0.84, 'C': 0.76, 'N': 0.71, 'O': 0.66, 'F': 0.57,
    'Na': 1.66, 'Mg': 1.41, 'Al': 1.21, 'Si': 1.11, 'P': 1.07, 'S': 1.05, 'Cl': 1.02,
    'K': 2.03, 'Ca': 1.76, 'Sc': 1.70, 'Ti': 1.60, 'V': 1.53, 'Cr': 1.39, 'Mn': 1.39,
    'Fe': 1.32, 'Co': 1.26, 'Ni': 1.24, 'Cu': 1.32, 'Zn': 1.22, 'Ga': 1.22, 'Ge': 1.20,
    'As': 1.19, 'Se': 1.20, 'Br': 1.20, 'Rb': 2.20, 'Sr': 1.95, 'Y': 1.90, 'Zr': 1.75,
    'Nb': 1.64, 'Mo': 1.54, 'Ag': 1.45, 'Cd': 1.44, 'Sn': 1.39, 'Sb': 1.39, 'Te': 1.38,
    'I': 1.39, 'Ba': 2.15, 'La': 2.07, 'Ce': 2.04, 'W': 1.62, 'Pb': 1.46, 'Bi': 1.48, 'U': 1.96,
}

ATOMIC_MASS = {
    'H': 1.008, 'Li': 6.941, 'Be': 9.012, 'B': 10.81, 'C': 12.01, 'N': 14.01, 'O': 16.00, 'F': 19.00,
    'Na': 22.99, 'Mg': 24.31, 'Al': 26.98, 'Si': 28.09, 'P': 30.97, 'S': 32.07, 'Cl': 35.45,
    'K': 39.10, 'Ca': 40.08, 'Sc': 44.96, 'Ti': 47.87, 'V': 50.94, 'Cr': 52.00, 'Mn': 54.94,
    'Fe': 55.85, 'Co': 58.93, 'Ni': 58.69, 'Cu': 63.55, 'Zn': 65.38, 'Ga': 69.72, 'Ge': 72.63,
    'As': 74.92, 'Se': 78.97, 'Br': 79.90, 'Rb': 85.47, 'Sr': 87.62, 'Y': 88.91, 'Zr': 91.22,
    'Nb': 92.91, 'Mo': 95.95, 'Ag': 107.87, 'Cd': 112.41, 'Sn': 118.71, 'Sb': 121.76, 'Te': 127.60,
    'I': 126.90, 'Ba': 137.33, 'La': 138.91, 'Ce': 140.12, 'W': 183.84, 'Pb': 207.2, 'Bi': 208.98, 'U': 238.03,
}

COMMON_OX_STATE = {
    'H': 1, 'Li': 1, 'Be': 2, 'B': 3, 'C': 4, 'N': -3, 'O': -2, 'F': -1,
    'Na': 1, 'Mg': 2, 'Al': 3, 'Si': 4, 'P': 5, 'S': -2, 'Cl': -1,
    'K': 1, 'Ca': 2, 'Sc': 3, 'Ti': 4, 'V': 5, 'Cr': 3, 'Mn': 2,
    'Fe': 3, 'Co': 2, 'Ni': 2, 'Cu': 2, 'Zn': 2, 'Ga': 3, 'Ge': 4,
    'As': 3, 'Se': -2, 'Br': -1, 'Rb': 1, 'Sr': 2, 'Y': 3, 'Zr': 4,
    'Nb': 5, 'Mo': 6, 'Ag': 1, 'Cd': 2, 'Sn': 4, 'Sb': 3, 'Te': -2,
    'I': -1, 'Ba': 2, 'La': 3, 'Ce': 3, 'W': 6, 'Pb': 2, 'Bi': 3, 'U': 6,
}

IONIZATION_ENERGY = {
    'H': 13.60, 'Li': 5.39, 'Be': 9.32, 'B': 8.30, 'C': 11.26, 'N': 14.53, 'O': 13.62, 'F': 17.42,
    'Na': 5.14, 'Mg': 7.65, 'Al': 5.99, 'Si': 8.15, 'P': 10.49, 'S': 10.36, 'Cl': 12.97,
    'K': 4.34, 'Ca': 6.11, 'Sc': 6.56, 'Ti': 6.83, 'V': 6.75, 'Cr': 6.77, 'Mn': 7.43,
    'Fe': 7.90, 'Co': 7.88, 'Ni': 7.64, 'Cu': 7.73, 'Zn': 9.39, 'Ga': 6.00, 'Ge': 7.90,
    'As': 9.79, 'Se': 9.75, 'Br': 11.81, 'Rb': 4.18, 'Sr': 5.69, 'Y': 6.22, 'Zr': 6.63,
    'Nb': 6.76, 'Mo': 7.09, 'Ag': 7.58, 'Cd': 8.99, 'Sn': 7.34, 'Sb': 8.61, 'Te': 9.01,
    'I': 10.45, 'Ba': 5.21, 'La': 5.58, 'Ce': 5.54, 'W': 7.86, 'Pb': 7.42, 'Bi': 7.29, 'U': 6.19,
}

ELECTRON_AFFINITY = {
    'H': 0.75, 'Li': 0.62, 'Be': 0.0, 'B': 0.28, 'C': 1.26, 'N': 0.0, 'O': 1.46, 'F': 3.40,
    'Na': 0.55, 'Mg': 0.0, 'Al': 0.43, 'Si': 1.39, 'P': 0.75, 'S': 2.08, 'Cl': 3.61,
    'K': 0.50, 'Ca': 0.02, 'Sc': 0.19, 'Ti': 0.08, 'V': 0.53, 'Cr': 0.67, 'Mn': 0.0,
    'Fe': 0.15, 'Co': 0.66, 'Ni': 1.16, 'Cu': 1.24, 'Zn': 0.0, 'Ga': 0.43, 'Ge': 1.23,
    'As': 0.80, 'Se': 2.02, 'Br': 3.36, 'Rb': 0.49, 'Sr': 0.05, 'Y': 0.31, 'Zr': 0.43,
    'Nb': 0.89, 'Mo': 0.75, 'Ag': 1.30, 'Cd': 0.0, 'Sn': 1.11, 'Sb': 1.05, 'Te': 1.97,
    'I': 3.06, 'Ba': 0.14, 'La': 0.47, 'Ce': 0.65, 'W': 0.82, 'Pb': 0.36, 'Bi': 0.94, 'U': 0.0,
}

ELEMENT_GROUP = {
    'H': 1, 'Li': 1, 'Be': 2, 'B': 13, 'C': 14, 'N': 15, 'O': 16, 'F': 17,
    'Na': 1, 'Mg': 2, 'Al': 13, 'Si': 14, 'P': 15, 'S': 16, 'Cl': 17,
    'K': 1, 'Ca': 2, 'Sc': 3, 'Ti': 4, 'V': 5, 'Cr': 6, 'Mn': 7,
    'Fe': 8, 'Co': 9, 'Ni': 10, 'Cu': 11, 'Zn': 12, 'Ga': 13, 'Ge': 14,
    'As': 15, 'Se': 16, 'Br': 17, 'Rb': 1, 'Sr': 2, 'Y': 3, 'Zr': 4,
    'Nb': 5, 'Mo': 6, 'Ag': 11, 'Cd': 12, 'Sn': 14, 'Sb': 15, 'Te': 16,
    'I': 17, 'Ba': 2, 'La': 3, 'Ce': 3, 'W': 6, 'Pb': 14, 'Bi': 15, 'U': 3,
}

ELEMENT_PERIOD = {
    'H': 1, 'Li': 2, 'Be': 2, 'B': 2, 'C': 2, 'N': 2, 'O': 2, 'F': 2,
    'Na': 3, 'Mg': 3, 'Al': 3, 'Si': 3, 'P': 3, 'S': 3, 'Cl': 3,
    'K': 4, 'Ca': 4, 'Sc': 4, 'Ti': 4, 'V': 4, 'Cr': 4, 'Mn': 4,
    'Fe': 4, 'Co': 4, 'Ni': 4, 'Cu': 4, 'Zn': 4, 'Ga': 4, 'Ge': 4,
    'As': 4, 'Se': 4, 'Br': 4, 'Rb': 5, 'Sr': 5, 'Y': 5, 'Zr': 5,
    'Nb': 5, 'Mo': 5, 'Ag': 5, 'Cd': 5, 'Sn': 5, 'Sb': 5, 'Te': 5,
    'I': 5, 'Ba': 6, 'La': 6, 'Ce': 6, 'W': 6, 'Pb': 6, 'Bi': 6, 'U': 7,
}

CHALCOGENS = {'O', 'S', 'Se', 'Te'}
HALOGENS = {'F', 'Cl', 'Br', 'I'}
TRANSITION_METALS = {
    'Sc', 'Ti', 'V', 'Cr', 'Mn', 'Fe', 'Co', 'Ni', 'Cu', 'Zn',
    'Y', 'Zr', 'Nb', 'Mo', 'Ag', 'Cd', 'W',
}
ALKALI_ALKALINE = {'Li', 'Na', 'K', 'Rb', 'Ca', 'Mg', 'Sr', 'Ba', 'Be'}


def get_node_features(elem: str, crystal_system: str = 'unknown') -> np.ndarray:
    """Compute 100-dim node feature vector for a mineral atom."""
    features = np.zeros(NODE_FEATURE_DIM, dtype=np.float32)

    if elem in ELEMENT_TO_IDX:
        features[ELEMENT_TO_IDX[elem]] = 1.0

    offset = NUM_ELEMENTS
    features[offset + 0] = ATOMIC_NUMBER.get(elem, 0) / 100.0
    features[offset + 1] = PAULING_EN.get(elem, 1.5) / 4.0
    features[offset + 2] = ATOMIC_RADIUS.get(elem, 1.5) / 3.0
    features[offset + 3] = ATOMIC_MASS.get(elem, 100.0) / 240.0
    features[offset + 4] = 1.0 if elem in METALS else 0.0
    features[offset + 5] = 1.0 if elem in TRANSITION_METALS else 0.0
    features[offset + 6] = 1.0 if elem in ALKALI_ALKALINE else 0.0
    features[offset + 7] = 1.0 if elem in CHALCOGENS else 0.0
    features[offset + 8] = 1.0 if elem in HALOGENS else 0.0
    features[offset + 9] = ELEMENT_GROUP.get(elem, 0) / 18.0
    features[offset + 10] = ELEMENT_PERIOD.get(elem, 0) / 7.0
    features[offset + 11] = COMMON_OX_STATE.get(elem, 0) / 8.0
    features[offset + 12] = IONIZATION_ENERGY.get(elem, 10.0) / 25.0
    features[offset + 13] = ELECTRON_AFFINITY.get(elem, 0.0) / 4.0

    cs = crystal_system.lower() if crystal_system else 'unknown'
    cs_offset = offset + 14
    if cs in CRYSTAL_SYSTEM_TO_IDX:
        features[cs_offset + CRYSTAL_SYSTEM_TO_IDX[cs]] = 1.0

    return features


def cif_to_graph(cif_path: str, radius: float = 8.0, max_neighbors: int = 12):
    """
    Convert a CIF file to a PyG Data object.

    Returns:
        data: PyG Data with x, edge_index, edge_type
        structure: pymatgen Structure (for coordinate extraction)
        elements: list of element strings per site
        crystal_system: detected crystal system string
    """
    from pymatgen.core import Structure
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

    structure = Structure.from_file(cif_path)
    n_atoms = len(structure)

    # Detect crystal system
    try:
        sga = SpacegroupAnalyzer(structure, symprec=0.1)
        crystal_system = sga.get_crystal_system()
    except Exception:
        crystal_system = 'unknown'

    # Check elements are in vocabulary
    elements = [str(site.specie) for site in structure]
    unsupported = set(elements) - set(MINERAL_ELEMENTS)
    if unsupported:
        raise ValueError(
            f"CIF contains unsupported elements: {unsupported}. "
            f"Supported: {', '.join(MINERAL_ELEMENTS)}"
        )

    # Node features
    node_features = np.array([
        get_node_features(elem, crystal_system) for elem in elements
    ], dtype=np.float32)

    # Edge construction with PBC
    all_neighbors = structure.get_all_neighbors(radius, include_index=True)

    edge_src, edge_dst, edge_types = [], [], []
    for i, neighbors in enumerate(all_neighbors):
        neighbors_sorted = sorted(neighbors, key=lambda x: x[1])[:max_neighbors]
        for neighbor in neighbors_sorted:
            j = neighbor[2]
            edge_src.append(i)
            edge_dst.append(j)
            edge_types.append(classify_bond_type(elements[i], elements[j]))

    if len(edge_src) == 0:
        edge_src = list(range(n_atoms))
        edge_dst = list(range(n_atoms))
        edge_types = [0] * n_atoms

    data = Data(
        x=torch.tensor(node_features, dtype=torch.float32),
        edge_index=torch.tensor([edge_src, edge_dst], dtype=torch.long),
        edge_type=torch.tensor(edge_types, dtype=torch.long),
    )
    data.elements = elements
    data.n_atoms = n_atoms
    data.crystal_system = crystal_system

    return data, structure, elements, crystal_system
