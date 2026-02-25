"""Helper functions module"""

import torch
import numpy as np
import random
from typing import Tuple, List


def set_seed(seed: int) -> None:
    """Set random seeds for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(cuda_id: int = 0) -> torch.device:
    """Get device (CUDA or CPU)"""
    if torch.cuda.is_available():
        return torch.device(f'cuda:{cuda_id}')
    return torch.device('cpu')


def get_available_devices() -> List[int]:
    """Get list of available CUDA device IDs"""
    if not torch.cuda.is_available():
        return []
    return list(range(torch.cuda.device_count()))


def get_model_size(model: torch.nn.Module) -> Tuple[int, int]:
    """Get model size in MB and parameter count"""
    total_params = sum(p.numel() for p in model.parameters())
    total_trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    # Estimate memory (assuming float32 = 4 bytes)
    model_size_mb = (total_params * 4) / (1024 * 1024)

    return model_size_mb, total_trainable_params


def count_parameters(model: torch.nn.Module) -> int:
    """Count total parameters in model"""
    return sum(p.numel() for p in model.parameters())


def count_trainable_parameters(model: torch.nn.Module) -> int:
    """Count trainable parameters in model"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def freeze_model(model: torch.nn.Module) -> None:
    """Freeze all model parameters"""
    for param in model.parameters():
        param.requires_grad = False


def unfreeze_model(model: torch.nn.Module) -> None:
    """Unfreeze all model parameters"""
    for param in model.parameters():
        param.requires_grad = True


def freeze_layer(model: torch.nn.Module, layer_name: str) -> None:
    """Freeze specific layer parameters"""
    for name, param in model.named_parameters():
        if layer_name in name:
            param.requires_grad = False


def unfreeze_layer(model: torch.nn.Module, layer_name: str) -> None:
    """Unfreeze specific layer parameters"""
    for name, param in model.named_parameters():
        if layer_name in name:
            param.requires_grad = True


def get_layer(model: torch.nn.Module, layer_name: str) -> torch.nn.Module:
    """Get specific layer from model"""
    parts = layer_name.split('.')
    layer = model
    for part in parts:
        layer = getattr(layer, part)
    return layer


def format_time(seconds: float) -> str:
    """Format seconds to human-readable time"""
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        minutes = seconds / 60
        return f"{minutes:.1f}m"
    else:
        hours = seconds / 3600
        return f"{hours:.1f}h"


def format_size(bytes_size: int) -> str:
    """Format bytes to human-readable size"""
    for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
        if bytes_size < 1024:
            return f"{bytes_size:.1f}{unit}"
        bytes_size /= 1024
    return f"{bytes_size:.1f}PB"


class AverageMeter:
    """Compute and store the average and current value"""

    def __init__(self, name: str, fmt: str = ':f'):
        """Initialize average meter"""
        self.name = name
        self.fmt = fmt
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val: float, n: int = 1) -> None:
        """Update meter value"""
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

    def reset(self) -> None:
        """Reset meter"""
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def __str__(self) -> str:
        """String representation"""
        fmtstr = '{name} {val' + self.fmt + '} ({avg' + self.fmt + '})'
        return fmtstr.format(name=self.name, val=self.val, avg=self.avg)


def accuracy(output: torch.Tensor, target: torch.Tensor, topk: Tuple[int] = (1,)) -> List[float]:
    """Compute accuracy metric"""
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)

        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))

        res = []
        for k in topk:
            correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
            acc_k = correct_k.mul_(100.0 / batch_size)
            res.append(acc_k.item())

        return res
