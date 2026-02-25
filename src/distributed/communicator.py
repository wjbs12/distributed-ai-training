"""Distributed communication module"""

import torch
import torch.distributed as dist
from typing import Optional, List
from torch import Tensor


class DistributedCommunicator:
    """Handle distributed communication between processes"""

    def __init__(self, backend: str = 'nccl', init_method: str = 'env://'):
        """Initialize distributed communicator"""
        self.backend = backend
        self.init_method = init_method
        self.is_initialized = False

    def initialize(self, rank: int, world_size: int, master_addr: str = 'localhost',
                   master_port: int = 29500) -> None:
        """Initialize distributed training"""
        import os

        if not torch.cuda.is_available():
            print("CUDA not available. Skipping distributed initialization.")
            return

        # Set environment variables
        os.environ['MASTER_ADDR'] = master_addr
        os.environ['MASTER_PORT'] = str(master_port)

        try:
            dist.init_process_group(
                backend=self.backend,
                init_method=self.init_method,
                rank=rank,
                world_size=world_size
            )
            self.is_initialized = True
            print(f"Distributed training initialized. Rank: {rank}, World size: {world_size}")
        except Exception as e:
            print(f"Failed to initialize distributed training: {e}")

    def is_distributed(self) -> bool:
        """Check if distributed training is enabled"""
        return dist.is_available() and dist.is_initialized()

    def get_rank(self) -> int:
        """Get current process rank"""
        if self.is_distributed():
            return dist.get_rank()
        return 0

    def get_world_size(self) -> int:
        """Get total number of processes"""
        if self.is_distributed():
            return dist.get_world_size()
        return 1

    def barrier(self) -> None:
        """Synchronize all processes"""
        if self.is_distributed():
            dist.barrier()

    def all_reduce(self, tensor: Tensor, op: str = 'mean') -> Tensor:
        """All-reduce operation"""
        if not self.is_distributed():
            return tensor

        dist.all_reduce(tensor, op=getattr(dist.ReduceOp, op.upper()))
        if op == 'mean':
            tensor = tensor / self.get_world_size()

        return tensor

    def broadcast(self, tensor: Tensor, src_rank: int = 0) -> Tensor:
        """Broadcast tensor from source rank"""
        if self.is_distributed():
            dist.broadcast(tensor, src=src_rank)
        return tensor

    def finalize(self) -> None:
        """Finalize distributed training"""
        if self.is_distributed():
            dist.destroy_process_group()
            self.is_initialized = False


class GradientSynchronizer:
    """Synchronize gradients across processes"""

    def __init__(self, model: torch.nn.Module, communicator: DistributedCommunicator):
        """Initialize gradient synchronizer"""
        self.model = model
        self.communicator = communicator

    def synchronize_gradients(self) -> None:
        """Synchronize gradients across all processes"""
        if not self.communicator.is_distributed():
            return

        for param in self.model.parameters():
            if param.grad is not None:
                # All-reduce gradients
                self.communicator.all_reduce(param.grad, op='sum')

                # Average gradients
                param.grad.data = param.grad.data / self.communicator.get_world_size()

    def synchronize_model(self) -> None:
        """Synchronize model parameters across all processes"""
        if not self.communicator.is_distributed():
            return

        for param in self.model.parameters():
            self.communicator.broadcast(param.data, src_rank=0)


class DataParallelSynchronizer:
    """Synchronizer for data parallelism"""

    def __init__(self, model: torch.nn.Module, communicator: DistributedCommunicator):
        """Initialize data parallel synchronizer"""
        self.model = model
        self.communicator = communicator
        self.gradient_accumulation_steps = 1

    def set_gradient_accumulation_steps(self, steps: int) -> None:
        """Set gradient accumulation steps"""
        self.gradient_accumulation_steps = steps

    def synchronize(self, current_step: int) -> None:
        """Synchronize gradients if needed"""
        if (current_step + 1) % self.gradient_accumulation_steps == 0:
            self._sync_gradients()

    def _sync_gradients(self) -> None:
        """Perform actual gradient synchronization"""
        synchronizer = GradientSynchronizer(self.model, self.communicator)
        synchronizer.synchronize_gradients()
