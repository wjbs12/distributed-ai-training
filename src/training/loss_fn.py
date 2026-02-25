"""Loss functions module"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class CrossEntropyLoss(nn.Module):
    """Cross-entropy loss wrapper"""

    def __init__(self, num_classes: int, label_smoothing: float = 0.0):
        """Initialize cross-entropy loss"""
        super().__init__()
        self.loss_fn = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
        self.num_classes = num_classes

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute loss"""
        return self.loss_fn(logits, targets)


class FocalLoss(nn.Module):
    """Focal loss for imbalanced classification"""

    def __init__(self, alpha: float = 0.25, gamma: float = 2.0):
        """Initialize focal loss"""
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute focal loss"""
        ce_loss = F.cross_entropy(logits, targets, reduction='none')
        p = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - p) ** self.gamma * ce_loss
        return focal_loss.mean()


class LabelSmoothingLoss(nn.Module):
    """Label smoothing loss"""

    def __init__(self, num_classes: int, smoothing: float = 0.1):
        """Initialize label smoothing loss"""
        super().__init__()
        self.num_classes = num_classes
        self.smoothing = smoothing
        self.confidence = 1.0 - smoothing

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute label smoothing loss"""
        log_probs = F.log_softmax(logits, dim=-1)

        # Create smoothed labels
        with torch.no_grad():
            true_dist = torch.zeros_like(log_probs)
            true_dist.fill_(self.smoothing / (self.num_classes - 1))
            true_dist.scatter_(1, targets.data.unsqueeze(1), self.confidence)

        return torch.mean(torch.sum(-true_dist * log_probs, dim=-1))


def get_loss_fn(loss_name: str = 'crossentropy', **kwargs) -> nn.Module:
    """Get loss function by name"""
    loss_fn_map = {
        'crossentropy': CrossEntropyLoss,
        'focal': FocalLoss,
        'label_smoothing': LabelSmoothingLoss,
    }

    if loss_name not in loss_fn_map:
        raise ValueError(f"Unknown loss function: {loss_name}")

    return loss_fn_map[loss_name](**kwargs)
