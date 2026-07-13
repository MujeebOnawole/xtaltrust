"""
data_module.py - Data loading utilities for XtalTrust
"""

import os
import torch
import pandas as pd
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from typing import List, Tuple
import logging

logger = logging.getLogger(__name__)


def load_dataset(
    graphs_path: str,
    meta_path: str,
    property_names: list = None,
) -> Tuple[List[Data], pd.DataFrame]:
    """Load graphs and metadata."""
    logger.info(f"Loading graphs from {graphs_path}")
    graphs = torch.load(graphs_path, weights_only=False)

    logger.info(f"Loading metadata from {meta_path}")
    meta_df = pd.read_csv(meta_path)

    # Assign labels if not already present
    if property_names and (not hasattr(graphs[0], 'y') or graphs[0].y is None):
        for i, graph in enumerate(graphs):
            if i < len(meta_df):
                labels = []
                for prop in property_names:
                    val = meta_df.iloc[i].get(prop, float('nan'))
                    labels.append(float(val) if pd.notna(val) else float('nan'))
                graph.y = torch.tensor(labels, dtype=torch.float32)

    logger.info(f"Loaded {len(graphs)} graphs")
    return graphs, meta_df


def get_data_splits(
    graphs: List[Data],
    meta_df: pd.DataFrame,
) -> Tuple[List[Data], List[Data], List[Data]]:
    """Split graphs by 'group' column in metadata."""
    train, val, test = [], [], []

    for i, graph in enumerate(graphs):
        if i < len(meta_df):
            group = meta_df.iloc[i].get('group', 'training')
            if group == 'training':
                train.append(graph)
            elif group in ('valid', 'validation'):
                val.append(graph)
            elif group == 'test':
                test.append(graph)
            else:
                train.append(graph)

    logger.info(f"Split: train={len(train)}, val={len(val)}, test={len(test)}")
    return train, val, test


def create_dataloaders(
    train_graphs: List[Data],
    val_graphs: List[Data],
    test_graphs: List[Data],
    batch_size: int = 32,
    num_workers: int = 0,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Create DataLoaders for train/val/test."""
    return (
        DataLoader(train_graphs, batch_size=batch_size, shuffle=True, num_workers=num_workers),
        DataLoader(val_graphs, batch_size=batch_size, shuffle=False, num_workers=num_workers),
        DataLoader(test_graphs, batch_size=batch_size, shuffle=False, num_workers=num_workers),
    )
