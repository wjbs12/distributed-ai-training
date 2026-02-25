"""Model parallelism core module"""

import torch
import torch.nn as nn
from typing import List, Tuple, Optional
from torch import Tensor


class ModelParallelWrapper:
    """Wrapper for model parallelism"""

    def __init__(self, model: nn.Module, device_ids: List[int]):
        """Initialize model parallel wrapper"""
        self.model = model
        self.device_ids = device_ids
        self.num_devices = len(device_ids)

        if self.num_devices == 1:
            self.model = self.model.to(f'cuda:{device_ids[0]}')
        else:
            # For multi-GPU, use DataParallel for simplicity
            self.model = nn.DataParallel(model, device_ids=device_ids)

    def forward(self, x: Tensor, target: Optional[Tensor] = None) -> Tensor:
        """Forward pass"""
        return self.model(x)

    def backward(self, loss: Tensor) -> None:
        """Backward pass"""
        loss.backward()

    def zero_grad(self) -> None:
        """Zero gradients"""
        self.model.zero_grad()

    def state_dict(self) -> dict:
        """Get state dict"""
        if self.num_devices > 1:
            return self.model.module.state_dict()
        return self.model.state_dict()

    def load_state_dict(self, state_dict: dict) -> None:
        """Load state dict"""
        if self.num_devices > 1:
            self.model.module.load_state_dict(state_dict)
        else:
            self.model.load_state_dict(state_dict)

    def to(self, device) -> 'ModelParallelWrapper':
        """Move model to device"""
        self.model = self.model.to(device)
        return self

    def train(self) -> 'ModelParallelWrapper':
        """Set model to training mode"""
        self.model.train()
        return self

    def eval(self) -> 'ModelParallelWrapper':
        """Set model to evaluation mode"""
        self.model.eval()
        return self

    def parameters(self):
        """Get model parameters"""
        return self.model.parameters()

    def named_parameters(self):
        """Get named parameters"""
        return self.model.named_parameters()


class PipelineParallel:
    """Pipeline parallelism for sequential model"""

    def __init__(self, model_partitions: List[nn.Module], device_ids: List[int]):
        """Initialize pipeline parallelism"""
        self.partitions = model_partitions
        self.device_ids = device_ids
        self.num_stages = len(model_partitions)

        if len(device_ids) < len(model_partitions):
            raise ValueError(f"Number of devices ({len(device_ids)}) must >= number of partitions ({len(model_partitions)})")

        # Move partitions to devices
        for i, partition in enumerate(self.partitions):
            partition = partition.to(f'cuda:{device_ids[i]}')

    def forward(self, x: Tensor, micro_batches: int = 1) -> Tensor:
        """Forward pass with pipeline parallelism"""
        batch_size = x.size(0)
        micro_batch_size = batch_size // micro_batches

        outputs = []

        for micro_batch_idx in range(micro_batches):
            start_idx = micro_batch_idx * micro_batch_size
            end_idx = (micro_batch_idx + 1) * micro_batch_size

            # Forward pass through all stages
            hidden = x[start_idx:end_idx]

            for stage_idx, partition in enumerate(self.partitions[:-1]):  # All but last
                device = f'cuda:{self.device_ids[stage_idx]}'
                hidden = hidden.to(device)
                hidden = partition(hidden)

            # Last partition (may include final layer)
            device = f'cuda:{self.device_ids[-1]}'
            hidden = hidden.to(device)
            output = self.partitions[-1](hidden)
            outputs.append(output)

        return torch.cat(outputs, dim=0)

    def backward(self, loss: Tensor) -> None:
        """Backward pass"""
        loss.backward()

    def zero_grad(self) -> None:
        """Zero gradients"""
        for partition in self.partitions:
            partition.zero_grad()

    def parameters(self):
        """Get parameters from all partitions"""
        for partition in self.partitions:
            for param in partition.parameters():
                yield param

    def state_dict(self) -> dict:
        """Get state dict from all partitions"""
        state_dicts = {}
        for i, partition in enumerate(self.partitions):
            state_dicts[f'partition_{i}'] = partition.state_dict()
        return state_dicts

    def load_state_dict(self, state_dicts: dict) -> None:
        """Load state dicts to all partitions"""
        for i, partition in enumerate(self.partitions):
            if f'partition_{i}' in state_dicts:
                partition.load_state_dict(state_dicts[f'partition_{i}'])


def split_model(model: nn.Module, num_partitions: int, device_ids: List[int]) -> PipelineParallel:
    """Split model for pipeline parallelism"""
    if hasattr(model, 'get_partitions'):
        partitions = model.get_partitions()
    else:
        # Default: evenly split modules
        modules = list(model.children())
        partition_size = len(modules) // num_partitions
        partitions = []

        for i in range(num_partitions):
            start_idx = i * partition_size
            end_idx = (i + 1) * partition_size if i < num_partitions - 1 else len(modules)
            partition = nn.Sequential(*modules[start_idx:end_idx])
            partitions.append(partition)

    return PipelineParallel(partitions, device_ids)
