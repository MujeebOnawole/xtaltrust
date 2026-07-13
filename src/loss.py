"""
loss.py - Multi-Task Loss Functions for XtalTrust

Implements:
1. Masked MSE loss (handles NaN values)
2. Inverse-variance property weighting
3. Per-property MAE metrics
"""

import torch
import numpy as np
from typing import Dict, List, Optional, Tuple


def masked_mse_loss(
    outputs: torch.Tensor,
    targets: torch.Tensor,
    weights: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    MSE loss with NaN masking and optional inverse-variance property weights.

    Args:
        outputs: Model predictions (batch, num_properties)
        targets: Ground truth values (batch, num_properties)
        weights: Optional property weights (num_properties,)

    Returns:
        Scalar loss tensor
    """
    if outputs.dim() == 1:
        outputs = outputs.unsqueeze(1)
    if targets.dim() == 1:
        targets = targets.unsqueeze(1)

    valid_mask = ~torch.isnan(targets)

    if valid_mask.sum() == 0:
        return torch.tensor(0.0, device=outputs.device, requires_grad=True)

    # Replace NaN with 0 before computing errors to avoid NaN gradients
    # (torch.where backward: 0 * NaN = NaN in IEEE 754)
    safe_targets = torch.where(valid_mask, targets, torch.zeros_like(targets))
    squared_errors = (outputs - safe_targets) ** 2
    masked_errors = torch.where(valid_mask, squared_errors, torch.zeros_like(squared_errors))

    if weights is not None:
        masked_errors = masked_errors * weights.view(1, -1).expand_as(masked_errors)

    loss = masked_errors.sum() / valid_mask.sum()

    if torch.isnan(loss) or torch.isinf(loss):
        return torch.tensor(0.0, device=outputs.device, requires_grad=True)

    return loss


def mtl_loss(
    outputs: torch.Tensor,
    targets: torch.Tensor,
    property_weights: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Combined multi-task loss (no physics constraint for minerals).

    Args:
        outputs: Model predictions (batch, num_properties)
        targets: Ground truth values (batch, num_properties)
        property_weights: Inverse-variance weights for each property

    Returns:
        Tuple of (total_loss, loss_components_dict)
    """
    mse = masked_mse_loss(outputs, targets, property_weights)
    return mse, {'mse_loss': mse.item(), 'total_loss': mse.item()}


def compute_per_property_mae(
    predictions: np.ndarray,
    targets: np.ndarray,
    property_names: List[str],
) -> Dict[str, float]:
    """Compute MAE for each property, handling NaN."""
    mae_dict = {}
    for i, prop in enumerate(property_names):
        mask = ~np.isnan(targets[:, i])
        if mask.sum() > 0:
            mae_dict[prop] = float(np.mean(np.abs(predictions[mask, i] - targets[mask, i])))
        else:
            mae_dict[prop] = float('nan')
    return mae_dict
