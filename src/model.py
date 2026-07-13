"""
model.py - RGCN Model for Mineral Crystal Structures

4 chemically-typed edge types (Covalent, Covalent-polar, Ionic, Metallic)
based on Pauling electronegativity differences.

2 MTL targets: formation_energy_per_atom, band_gap
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import RGCNConv, global_mean_pool
from torch_geometric.data import Data

from config import NONNEG_PROPERTIES, PROPERTY_NAMES


class XtalTrust(nn.Module):
    """
    Relational Graph Convolutional Network for Mineral Crystal Structures.

    Key features:
    - 4 edge types: COVALENT, COVALENT_POLAR, IONIC, METALLIC
    - Residual connections + LayerNorm
    - Softplus on non-negative properties (band_gap)
    - Global mean pooling → MLP → multi-property output
    """

    def __init__(
        self,
        node_feature_dim: int = 100,
        hidden_dim: int = 128,
        num_conv_layers: int = 3,
        num_edge_types: int = 4,
        dropout: float = 0.2,
        num_properties: int = 2,
        nonneg_indices: list = None,
    ):
        super().__init__()

        self.node_feature_dim = node_feature_dim
        self.hidden_dim = hidden_dim
        self.num_conv_layers = num_conv_layers
        self.num_edge_types = num_edge_types
        self.num_properties = num_properties
        self.nonneg_indices = nonneg_indices or []

        # Input projection
        self.input_proj = nn.Sequential(
            nn.Linear(node_feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        # RGCN convolution layers
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()

        for _ in range(num_conv_layers):
            self.convs.append(
                RGCNConv(hidden_dim, hidden_dim, num_relations=num_edge_types, aggr='mean')
            )
            self.norms.append(nn.LayerNorm(hidden_dim))

        self.dropout = nn.Dropout(dropout)

        # Output head
        self.output_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_properties)
        )

    def forward(self, data: Data) -> torch.Tensor:
        x = data.x
        edge_index = data.edge_index
        edge_type = data.edge_type if hasattr(data, 'edge_type') and data.edge_type is not None else None
        batch = data.batch

        # Input projection
        x = self.input_proj(x)

        # Graph convolutions with residual connections
        for conv, norm in zip(self.convs, self.norms):
            x_res = x
            x = conv(x, edge_index, edge_type)
            x = norm(x)
            x = F.relu(x)
            x = self.dropout(x)
            x = x + x_res

        # Global pooling
        x = global_mean_pool(x, batch)

        # Output
        out = self.output_head(x)

        # Apply softplus to non-negative properties (clone to avoid inplace)
        if self.nonneg_indices:
            out_list = list(out.split(1, dim=1))
            for idx in self.nonneg_indices:
                out_list[idx] = F.softplus(out_list[idx])
            out = torch.cat(out_list, dim=1)

        return out


def create_model(
    node_feature_dim: int = 100,
    hidden_dim: int = 128,
    num_conv_layers: int = 3,
    num_edge_types: int = 4,
    dropout: float = 0.2,
    num_properties: int = 2,
    property_names: list = None,
) -> XtalTrust:
    """Create model with automatic non-negativity constraint detection."""
    property_names = property_names or PROPERTY_NAMES

    # Detect non-negative property indices
    nonneg_indices = [
        i for i, name in enumerate(property_names)
        if name in NONNEG_PROPERTIES
    ]

    return XtalTrust(
        node_feature_dim=node_feature_dim,
        hidden_dim=hidden_dim,
        num_conv_layers=num_conv_layers,
        num_edge_types=num_edge_types,
        dropout=dropout,
        num_properties=num_properties,
        nonneg_indices=nonneg_indices,
    )


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
