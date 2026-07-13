"""
config.py - Configuration for XtalTrust

Relational GCN for mineral crystal structures from Materials Project.
4 chemically-typed edges (Covalent, Covalent-polar, Ionic, Metallic)
based on Pauling electronegativity differences.

2 MTL targets: formation_energy_per_atom, band_gap
"""

import os
import torch
from dataclasses import dataclass, field
from typing import List, Dict

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# =============================================================================
# EDGE TYPES — 4 bond types classified by Pauling electronegativity difference
# =============================================================================

EDGE_TYPES = {
    'COVALENT': 0,        # |delta_EN| < 0.5  (e.g., Si-O in quartz-like, C-C)
    'COVALENT_POLAR': 1,  # 0.5 <= |delta_EN| < 1.7  (e.g., Fe-S in pyrite, Al-O)
    'IONIC': 2,           # |delta_EN| >= 1.7  (e.g., Na-Cl, Ca-F)
    'METALLIC': 3,        # Both atoms are metals (e.g., Fe-Ni, Cu-Zn)
}

NUM_EDGE_TYPES = 4

# =============================================================================
# MINERAL ELEMENTS — 51 elements covering >99% of minerals
# =============================================================================

MINERAL_ELEMENTS = [
    # Row 1-2
    'H', 'Li', 'Be', 'B', 'C', 'N', 'O', 'F',
    'Na', 'Mg', 'Al', 'Si', 'P', 'S', 'Cl',
    # Row 3
    'K', 'Ca', 'Sc', 'Ti', 'V', 'Cr', 'Mn', 'Fe', 'Co', 'Ni', 'Cu', 'Zn',
    'Ga', 'Ge', 'As', 'Se', 'Br',
    # Row 4-5 (selected)
    'Rb', 'Sr', 'Y', 'Zr', 'Nb', 'Mo',
    'Ag', 'Cd', 'Sn', 'Sb', 'Te', 'I',
    'Ba', 'La', 'Ce',
    'W', 'Pb', 'Bi', 'U',
]

NUM_ELEMENTS = len(MINERAL_ELEMENTS)  # 51
ELEMENT_TO_IDX = {elem: i for i, elem in enumerate(MINERAL_ELEMENTS)}

# =============================================================================
# PAULING ELECTRONEGATIVITIES + METAL CLASSIFICATION
# =============================================================================

PAULING_EN = {
    'H': 2.20, 'He': 0.00,
    'Li': 0.98, 'Be': 1.57, 'B': 2.04, 'C': 2.55, 'N': 3.04, 'O': 3.44, 'F': 3.98,
    'Na': 0.93, 'Mg': 1.31, 'Al': 1.61, 'Si': 1.90, 'P': 2.19, 'S': 2.58, 'Cl': 3.16,
    'K': 0.82, 'Ca': 1.00, 'Sc': 1.36, 'Ti': 1.54, 'V': 1.63, 'Cr': 1.66,
    'Mn': 1.55, 'Fe': 1.83, 'Co': 1.88, 'Ni': 1.91, 'Cu': 1.90, 'Zn': 1.65,
    'Ga': 1.81, 'Ge': 2.01, 'As': 2.18, 'Se': 2.55, 'Br': 2.96,
    'Rb': 0.82, 'Sr': 0.95, 'Y': 1.22, 'Zr': 1.33, 'Nb': 1.60, 'Mo': 2.16,
    'Ag': 1.93, 'Cd': 1.69, 'Sn': 1.96, 'Sb': 2.05, 'Te': 2.10, 'I': 2.66,
    'Ba': 0.89, 'La': 1.10, 'Ce': 1.12,
    'W': 2.36, 'Pb': 2.33, 'Bi': 2.02, 'U': 1.38,
    # Extras that may appear in MP
    'Ru': 2.20, 'Rh': 2.28, 'Pd': 2.20, 'Pt': 2.28, 'Au': 2.54,
    'Hf': 1.30, 'Ta': 1.50, 'Re': 1.90, 'Os': 2.20, 'Ir': 2.20, 'Hg': 2.00,
    'Tl': 1.62, 'In': 1.78, 'Nd': 1.14, 'Sm': 1.17, 'Eu': 1.20, 'Gd': 1.20,
    'Tb': 1.20, 'Dy': 1.22, 'Ho': 1.23, 'Er': 1.24, 'Tm': 1.25, 'Yb': 1.10,
    'Lu': 1.27, 'Pr': 1.13, 'Th': 1.30,
}

# Metals set (for metallic bond classification)
METALS = {
    # Alkali
    'Li', 'Na', 'K', 'Rb', 'Cs',
    # Alkaline earth
    'Be', 'Mg', 'Ca', 'Sr', 'Ba',
    # Transition metals (3d)
    'Sc', 'Ti', 'V', 'Cr', 'Mn', 'Fe', 'Co', 'Ni', 'Cu', 'Zn',
    # Transition metals (4d)
    'Y', 'Zr', 'Nb', 'Mo', 'Ru', 'Rh', 'Pd', 'Ag', 'Cd',
    # Transition metals (5d)
    'Hf', 'Ta', 'W', 'Re', 'Os', 'Ir', 'Pt', 'Au', 'Hg',
    # Post-transition
    'Al', 'Ga', 'In', 'Sn', 'Tl', 'Pb', 'Bi',
    # Lanthanides
    'La', 'Ce', 'Pr', 'Nd', 'Sm', 'Eu', 'Gd', 'Tb', 'Dy', 'Ho', 'Er', 'Tm', 'Yb', 'Lu',
    # Actinides
    'Th', 'U',
}

# =============================================================================
# CRYSTAL SYSTEM ONE-HOT (7 systems)
# =============================================================================

CRYSTAL_SYSTEMS = ['triclinic', 'monoclinic', 'orthorhombic', 'tetragonal',
                   'trigonal', 'hexagonal', 'cubic']
CRYSTAL_SYSTEM_TO_IDX = {cs: i for i, cs in enumerate(CRYSTAL_SYSTEMS)}

# =============================================================================
# NODE FEATURE BREAKDOWN (100-dim, matching TMC for model reuse)
# =============================================================================
#
# ├── element_onehot: 51 dims
# ├── atomic_number_norm: 1 dim  (Z / 100)
# ├── electronegativity_norm: 1 dim  (EN / 4.0)
# ├── atomic_radius_norm: 1 dim  (radius / 3.0 Angstrom)
# ├── atomic_mass_norm: 1 dim  (mass / 240)
# ├── is_metal: 1 dim
# ├── is_transition_metal: 1 dim
# ├── is_alkali_alkaline: 1 dim
# ├── is_chalcogen: 1 dim  (O, S, Se, Te)
# ├── is_halogen: 1 dim  (F, Cl, Br, I)
# ├── group_norm: 1 dim  (group / 18)
# ├── period_norm: 1 dim  (period / 7)
# ├── oxidation_state_norm: 1 dim  (common ox state / 8)
# ├── ionization_energy_norm: 1 dim  (IE / 25 eV)
# ├── electron_affinity_norm: 1 dim  (EA / 4 eV)
# ├── crystal_system_onehot: 7 dims
# └── padding: 28 dims
# TOTAL: 51 + 14 + 7 + 28 = 100

NODE_FEATURE_DIM = 100

# =============================================================================
# TARGET PROPERTIES (2 MTL)
# =============================================================================

PROPERTY_NAMES = [
    'formation_energy_per_atom',  # eV/atom — thermodynamic stability
    'band_gap',                   # eV — electronic character (0 = metal)
]

# Non-negative properties (band_gap >= 0)
NONNEG_PROPERTIES = {'band_gap'}

# =============================================================================
# OPTUNA SEARCH SPACE
# =============================================================================

OPTUNA_SEARCH_SPACE = {
    'hidden_dim': [64, 128, 256],
    'num_conv_layers': (2, 5),       # int range
    'dropout': (0.05, 0.4),          # float range
    'lr': (1e-4, 1e-2),              # log float range
    'weight_decay': (1e-6, 1e-3),    # log float range
    'batch_size': [16, 32, 64],
}

# =============================================================================
# CONFIGURATION DATACLASS
# =============================================================================

@dataclass
class Configuration:
    """Configuration for XtalTrust."""

    # Task
    task_name: str = "mineral_rgcn_mtl"
    classification: bool = False

    # Paths
    data_dir: str = field(default_factory=lambda: os.path.join(SCRIPT_DIR, "data"))
    output_dir: str = field(default_factory=lambda: os.path.join(SCRIPT_DIR, "results"))
    cif_dir: str = field(default_factory=lambda: os.path.join(SCRIPT_DIR, "data", "cifs"))
    processed_dir: str = field(default_factory=lambda: os.path.join(SCRIPT_DIR, "data", "processed"))

    # Properties
    property_names: List[str] = field(default_factory=lambda: PROPERTY_NAMES.copy())
    primary_property: str = "formation_energy_per_atom"

    # Model
    node_feature_dim: int = NODE_FEATURE_DIM
    hidden_dim: int = 128
    num_conv_layers: int = 3
    num_edge_types: int = NUM_EDGE_TYPES
    dropout: float = 0.2

    # Training
    batch_size: int = 32
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    max_epochs: int = 200
    patience: int = 25

    # CV
    n_splits: int = 5
    n_repeats: int = 3

    # Optuna
    n_trials: int = 25

    # Device
    device: str = field(default_factory=lambda: "cuda" if torch.cuda.is_available() else "cpu")

    def __post_init__(self):
        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(self.data_dir, exist_ok=True)
        os.makedirs(self.cif_dir, exist_ok=True)
        os.makedirs(self.processed_dir, exist_ok=True)

    @property
    def num_properties(self) -> int:
        return len(self.property_names)

    @property
    def id_prop_path(self) -> str:
        return os.path.join(self.data_dir, "id_prop.csv")

    @property
    def property_stats_path(self) -> str:
        return os.path.join(self.data_dir, "property_stats.json")


def get_config() -> Configuration:
    """Get default configuration."""
    return Configuration()


# =============================================================================
# BOND TYPE CLASSIFICATION
# =============================================================================

def classify_bond_type(elem_i: str, elem_j: str) -> int:
    """
    Classify bond type between two elements using Pauling electronegativity.

    Returns:
        Edge type index (0=COVALENT, 1=COVALENT_POLAR, 2=IONIC, 3=METALLIC)
    """
    # Both metals → metallic bond
    if elem_i in METALS and elem_j in METALS:
        return EDGE_TYPES['METALLIC']

    # Electronegativity difference
    en_i = PAULING_EN.get(elem_i, 1.5)
    en_j = PAULING_EN.get(elem_j, 1.5)
    delta_en = abs(en_i - en_j)

    if delta_en < 0.5:
        return EDGE_TYPES['COVALENT']
    elif delta_en < 1.7:
        return EDGE_TYPES['COVALENT_POLAR']
    else:
        return EDGE_TYPES['IONIC']
