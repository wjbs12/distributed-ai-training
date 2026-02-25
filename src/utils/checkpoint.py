"""Checkpoint management module"""

import os
import torch
from pathlib import Path
from typing import Dict, Any, Optional


class CheckpointManager:
    """Manager for saving and loading model checkpoints"""

    def __init__(self, checkpoint_dir: str = './checkpoints'):
        """Initialize checkpoint manager"""
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def save(self, epoch: int, model: torch.nn.Module, optimizer: torch.optim.Optimizer,
             metrics: Dict[str, float], filename: str = None) -> str:
        """Save model checkpoint"""
        if filename is None:
            filename = f'checkpoint_epoch_{epoch:04d}.pt'

        checkpoint_path = self.checkpoint_dir / filename

        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'metrics': metrics,
        }

        torch.save(checkpoint, str(checkpoint_path))
        return str(checkpoint_path)

    def load(self, model: torch.nn.Module, optimizer: torch.optim.Optimizer,
             checkpoint_path: str) -> Dict[str, Any]:
        """Load model checkpoint"""
        checkpoint_path = Path(checkpoint_path)
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        checkpoint = torch.load(checkpoint_path, map_location='cpu')

        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

        return {
            'epoch': checkpoint['epoch'],
            'metrics': checkpoint.get('metrics', {}),
        }

    def save_best(self, model: torch.nn.Module, optimizer: torch.optim.Optimizer,
                  metrics: Dict[str, float]) -> str:
        """Save best model checkpoint"""
        return self.save(0, model, optimizer, metrics, filename='best_model.pt')

    def load_best(self, model: torch.nn.Module, optimizer: torch.optim.Optimizer) -> Dict[str, Any]:
        """Load best model checkpoint"""
        return self.load(model, optimizer, str(self.checkpoint_dir / 'best_model.pt'))

    def get_latest(self) -> Optional[str]:
        """Get latest checkpoint path"""
        checkpoints = list(self.checkpoint_dir.glob('checkpoint_epoch_*.pt'))
        if not checkpoints:
            return None
        return str(sorted(checkpoints)[-1])

    def load_latest(self, model: torch.nn.Module, optimizer: torch.optim.Optimizer) -> Dict[str, Any]:
        """Load latest checkpoint"""
        latest = self.get_latest()
        if latest is None:
            raise FileNotFoundError("No checkpoint found")
        return self.load(model, optimizer, latest)

    def cleanup_old_checkpoints(self, keep_last_n: int = 3) -> None:
        """Remove old checkpoints, keeping only the last n"""
        checkpoints = sorted(self.checkpoint_dir.glob('checkpoint_epoch_*.pt'))
        for checkpoint in checkpoints[:-keep_last_n]:
            checkpoint.unlink()

    def list_checkpoints(self) -> list:
        """List all available checkpoints"""
        return sorted(self.checkpoint_dir.glob('checkpoint_epoch_*.pt'))
