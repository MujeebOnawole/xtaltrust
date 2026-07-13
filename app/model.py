"""
model.py - XtalTrust model for inference

4 chemically-typed edge types (Covalent, Covalent-polar, Ionic, Metallic).
2 MTL targets: formation_energy_per_atom, band_gap.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import RGCNConv, global_mean_pool
from torch_geometric.data import Data

from config import NONNEG_PROPERTIES, PROPERTY_NAMES, NUM_EDGE_TYPES


class XtalTrust(nn.Module):
    def __init__(
        self,
        node_feature_dim: int = 100,
        hidden_dim: int = 256,
        num_conv_layers: int = 4,
        num_edge_types: int = NUM_EDGE_TYPES,
        dropout: float = 0.0,
        num_properties: int = 2,
        nonneg_indices: list = None,
    ):
        super().__init__()
        self.nonneg_indices = nonneg_indices or []

        self.input_proj = nn.Sequential(
            nn.Linear(node_feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(num_conv_layers):
            self.convs.append(
                RGCNConv(hidden_dim, hidden_dim, num_relations=num_edge_types, aggr='mean')
            )
            self.norms.append(nn.LayerNorm(hidden_dim))

        self.dropout = nn.Dropout(dropout)

        self.output_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_properties),
        )

    def forward(self, data: Data) -> torch.Tensor:
        x = data.x
        edge_index = data.edge_index
        edge_type = data.edge_type if hasattr(data, 'edge_type') else None
        batch = data.batch

        x = self.input_proj(x)

        for conv, norm in zip(self.convs, self.norms):
            x_res = x
            x = conv(x, edge_index, edge_type)
            x = norm(x)
            x = F.relu(x)
            x = self.dropout(x)
            x = x + x_res

        x = global_mean_pool(x, batch)
        out = self.output_head(x)

        if self.nonneg_indices:
            out_list = list(out.split(1, dim=1))
            for idx in self.nonneg_indices:
                out_list[idx] = F.softplus(out_list[idx])
            out = torch.cat(out_list, dim=1)

        return out


def create_model(property_names=None, **kwargs) -> XtalTrust:
    """Create model with automatic non-negativity detection."""
    property_names = property_names or PROPERTY_NAMES
    nonneg_indices = [
        i for i, name in enumerate(property_names) if name in NONNEG_PROPERTIES
    ]
    kwargs.setdefault('num_properties', len(property_names))
    return XtalTrust(nonneg_indices=nonneg_indices, **kwargs)
