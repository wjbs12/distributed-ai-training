"""Base model class"""

import torch
import torch.nn as nn
from abc import ABC, abstractmethod


class BaseModel(nn.Module, ABC):
    """Base class for all models"""

    def __init__(self, num_classes: int = 10):
        """Initialize base model"""
        super().__init__()
        self.num_classes = num_classes

    @abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass"""
        pass

    def get_model_name(self) -> str:
        """Get model name"""
        return self.__class__.__name__

    def get_model_size(self) -> tuple:
        """Get model size (MB) and parameter count"""
        total_params = sum(p.numel() for p in self.parameters())
        model_size_mb = (total_params * 4) / (1024 * 1024)
        return model_size_mb, total_params

    def print_model_info(self) -> None:
        """Print model information"""
        model_size, total_params = self.get_model_size()
        print(f"Model: {self.get_model_name()}")
        print(f"Total parameters: {total_params:,}")
        print(f"Model size: {model_size:.2f} MB")

    def freeze(self) -> None:
        """Freeze all parameters"""
        for param in self.parameters():
            param.requires_grad = False

    def unfreeze(self) -> None:
        """Unfreeze all parameters"""
        for param in self.parameters():
            param.requires_grad = True
