"""Model utility functions"""

import torch
import torch.nn as nn
from typing import Dict, Callable, Optional, List
from .resnet import resnet18, resnet34, resnet50, resnet101


# Model registry
MODEL_REGISTRY: Dict[str, Callable] = {
    'resnet18': resnet18,
    'resnet34': resnet34,
    'resnet50': resnet50,
    'resnet101': resnet101,
}


def create_model(model_name: str, num_classes: int = 10,
                 num_partitions: int = 1, **kwargs) -> nn.Module:
    """Create a model by name"""
    if model_name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model: {model_name}. Available models: {list(MODEL_REGISTRY.keys())}")

    return MODEL_REGISTRY[model_name](num_classes=num_classes, num_partitions=num_partitions, **kwargs)


def get_model_names() -> List[str]:
    """Get list of available model names"""
    return list(MODEL_REGISTRY.keys())


def register_model(name: str, model_fn: Callable) -> None:
    """Register a custom model"""
    MODEL_REGISTRY[name] = model_fn


def count_parameters(model: nn.Module) -> int:
    """Count total parameters"""
    return sum(p.numel() for p in model.parameters())


def count_trainable_parameters(model: nn.Module) -> int:
    """Count trainable parameters"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def freeze_model(model: nn.Module) -> None:
    """Freeze all parameters"""
    for param in model.parameters():
        param.requires_grad = False


def unfreeze_model(model: nn.Module) -> None:
    """Unfreeze all parameters"""
    for param in model.parameters():
        param.requires_grad = True


def get_model_info(model: nn.Module) -> Dict:
    """Get model information"""
    total_params = count_parameters(model)
    trainable_params = count_trainable_parameters(model)
    model_size_mb = (total_params * 4) / (1024 * 1024)

    return {
        'name': model.__class__.__name__,
        'total_parameters': total_params,
        'trainable_parameters': trainable_params,
        'model_size_mb': model_size_mb,
    }


def print_model_info(model: nn.Module) -> None:
    """Print model information"""
    info = get_model_info(model)
    print(f"Model: {info['name']}")
    print(f"Total parameters: {info['total_parameters']:,}")
    print(f"Trainable parameters: {info['trainable_parameters']:,}")
    print(f"Model size: {info['model_size_mb']:.2f} MB")


class ModelPartitioner:
    """Partition model for model parallelism"""

    def __init__(self, model: nn.Module, num_partitions: int = 2):
        """Initialize model partitioner"""
        self.model = model
        self.num_partitions = num_partitions

    def get_partitions(self) -> List[nn.Sequential]:
        """Get model partitions"""
        # For ResNet-like models
        if hasattr(self.model, 'get_partitions'):
            return self.model.get_partitions()

        # Default: split by layers
        modules = list(self.model.named_modules())
        modules_per_partition = len(modules) // self.num_partitions

        partitions = []
        current_partition = []

        for i, (name, module) in enumerate(modules):
            current_partition.append(module)
            if (i + 1) % modules_per_partition == 0 and len(partitions) < self.num_partitions - 1:
                partitions.append(nn.Sequential(*current_partition))
                current_partition = []

        if current_partition:
            partitions.append(nn.Sequential(*current_partition))

        return partitions
