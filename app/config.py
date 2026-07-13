"""
config.py - Inference-only configuration for XtalTrust HuggingFace Space

Element vocabulary, edge typing, node feature constants.
Stripped from the full training config for lightweight deployment.
"""

import os

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# =============================================================================
# EDGE TYPES - 4 bond types by Pauling electronegativity difference
# =============================================================================

EDGE_TYPES = {
    'COVALENT': 0,
    'COVALENT_POLAR': 1,
    'IONIC': 2,
    'METALLIC': 3,
}
NUM_EDGE_TYPES = 4

# =============================================================================
# MINERAL ELEMENTS - 51 elements covering >99% of minerals
# =============================================================================

MINERAL_ELEMENTS = [
    'H', 'Li', 'Be', 'B', 'C', 'N', 'O', 'F',
    'Na', 'Mg', 'Al', 'Si', 'P', 'S', 'Cl',
    'K', 'Ca', 'Sc', 'Ti', 'V', 'Cr', 'Mn', 'Fe', 'Co', 'Ni', 'Cu', 'Zn',
    'Ga', 'Ge', 'As', 'Se', 'Br',
    'Rb', 'Sr', 'Y', 'Zr', 'Nb', 'Mo',
    'Ag', 'Cd', 'Sn', 'Sb', 'Te', 'I',
    'Ba', 'La', 'Ce',
    'W', 'Pb', 'Bi', 'U',
]

NUM_ELEMENTS = len(MINERAL_ELEMENTS)  # 51
ELEMENT_TO_IDX = {elem: i for i, elem in enumerate(MINERAL_ELEMENTS)}

# =============================================================================
# PAULING ELECTRONEGATIVITIES
# =============================================================================

PAULING_EN = {
    'H': 2.20, 'Li': 0.98, 'Be': 1.57, 'B': 2.04, 'C': 2.55, 'N': 3.04,
    'O': 3.44, 'F': 3.98, 'Na': 0.93, 'Mg': 1.31, 'Al': 1.61, 'Si': 1.90,
    'P': 2.19, 'S': 2.58, 'Cl': 3.16, 'K': 0.82, 'Ca': 1.00, 'Sc': 1.36,
    'Ti': 1.54, 'V': 1.63, 'Cr': 1.66, 'Mn': 1.55, 'Fe': 1.83, 'Co': 1.88,
    'Ni': 1.91, 'Cu': 1.90, 'Zn': 1.65, 'Ga': 1.81, 'Ge': 2.01, 'As': 2.18,
    'Se': 2.55, 'Br': 2.96, 'Rb': 0.82, 'Sr': 0.95, 'Y': 1.22, 'Zr': 1.33,
    'Nb': 1.60, 'Mo': 2.16, 'Ag': 1.93, 'Cd': 1.69, 'Sn': 1.96, 'Sb': 2.05,
    'Te': 2.10, 'I': 2.66, 'Ba': 0.89, 'La': 1.10, 'Ce': 1.12, 'W': 2.36,
    'Pb': 2.33, 'Bi': 2.02, 'U': 1.38,
}

# Metals set
METALS = {
    'Li', 'Na', 'K', 'Rb', 'Cs', 'Be', 'Mg', 'Ca', 'Sr', 'Ba',
    'Sc', 'Ti', 'V', 'Cr', 'Mn', 'Fe', 'Co', 'Ni', 'Cu', 'Zn',
    'Y', 'Zr', 'Nb', 'Mo', 'Ag', 'Cd', 'W',
    'Al', 'Ga', 'Sn', 'Pb', 'Bi', 'La', 'Ce', 'U',
}

# =============================================================================
# CRYSTAL SYSTEMS
# =============================================================================

CRYSTAL_SYSTEMS = [
    'triclinic', 'monoclinic', 'orthorhombic', 'tetragonal',
    'trigonal', 'hexagonal', 'cubic',
]
CRYSTAL_SYSTEM_TO_IDX = {cs: i for i, cs in enumerate(CRYSTAL_SYSTEMS)}

# =============================================================================
# NODE FEATURES
# =============================================================================

NODE_FEATURE_DIM = 100

# =============================================================================
# TARGET PROPERTIES
# =============================================================================

PROPERTY_NAMES = ['formation_energy_per_atom', 'band_gap']
NONNEG_PROPERTIES = {'band_gap'}

PROPERTY_LABELS = {
    'formation_energy_per_atom': 'Formation Energy (eV/atom)',
    'band_gap': 'Band Gap (eV)',
}

PROPERTY_UNITS = {
    'formation_energy_per_atom': 'eV/atom',
    'band_gap': 'eV',
}

# Population means from training data (for XAI direction interpretation)
PROPERTY_MEANS = {
    'formation_energy_per_atom': -1.261,
    'band_gap': 1.127,
}

# =============================================================================
# MODEL HYPERPARAMETERS (from Optuna best trial)
# =============================================================================

BEST_HYPERPARAMETERS = {
    'hidden_dim': 256,
    'num_conv_layers': 4,
    'dropout': 0.0,  # inference mode
    'node_feature_dim': NODE_FEATURE_DIM,
}

MODEL_DIR = os.path.join(SCRIPT_DIR, 'models')

# =============================================================================
# BOND TYPE CLASSIFICATION
# =============================================================================

# =============================================================================
# COMPOUND CLASS DETECTION — chemical family from composition
# =============================================================================

# Anion sets for compound class detection
SULFIDE_ANIONS = {'S', 'Se', 'Te'}       # Chalcogenides (excluding O)
OXIDE_ANIONS = {'O'}
HALIDE_ANIONS = {'F', 'Cl', 'Br', 'I'}
CARBONATE_MARKERS = {'C', 'O'}           # Need both C and O

# Heavy-metal cations (used only to refine the chalcogenide class label)
HEAVY_METALS = {'Fe', 'Cu', 'Zn', 'Pb', 'Ni', 'Co', 'As', 'Sb', 'Bi', 'Cd'}

# Group 1/2 cations that commonly form carbonates
CARBONATE_CATIONS = {'Ca', 'Mg', 'Na', 'K'}

# =============================================================================
# BOND TYPE CLASSIFICATION
# =============================================================================

def classify_bond_type(elem_i: str, elem_j: str) -> int:
    """Classify bond by Pauling EN difference."""
    if elem_i in METALS and elem_j in METALS:
        return EDGE_TYPES['METALLIC']

    en_i = PAULING_EN.get(elem_i, 1.5)
    en_j = PAULING_EN.get(elem_j, 1.5)
    delta_en = abs(en_i - en_j)

    if delta_en < 0.5:
        return EDGE_TYPES['COVALENT']
    elif delta_en < 1.7:
        return EDGE_TYPES['COVALENT_POLAR']
    else:
        return EDGE_TYPES['IONIC']
