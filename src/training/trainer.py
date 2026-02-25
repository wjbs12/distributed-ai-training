"""Training module"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from typing import Optional, Dict, Any
import time
from tqdm import tqdm

from ..utils.checkpoint import CheckpointManager
from ..utils.logger import Logger, MetricsTracker
from ..utils.helpers import AverageMeter, accuracy
from ..distributed.communicator import DistributedCommunicator, GradientSynchronizer
from .loss_fn import get_loss_fn
from .metrics import Accuracy


class Trainer:
    """Main trainer class for distributed training"""

    def __init__(self, model: nn.Module, optimizer: optim.Optimizer, loss_fn: nn.Module,
                 device: torch.device, config: Optional[Dict[str, Any]] = None):
        """Initialize trainer"""
        self.model = model
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.device = device
        self.config = config or {}

        # Setup distributed training
        self.communicator = DistributedCommunicator()
        self.synchronizer = None
        if config and config.get('distributed', {}).get('enabled', False):
            distributed_config = config['distributed']
            self.communicator.initialize(
                rank=distributed_config.get('rank', 0),
                world_size=distributed_config.get('world_size', 1),
                master_addr=distributed_config.get('master_addr', 'localhost'),
                master_port=distributed_config.get('master_port', 29500)
            )
            self.synchronizer = GradientSynchronizer(self.model, self.communicator)

        # Setup logger and checkpoint manager
        log_dir = config.get('logging', {}).get('log_dir', './logs') if config else './logs'
        self.logger = Logger(log_dir=log_dir)
        checkpoint_dir = config.get('checkpoint', {}).get('checkpoint_dir', './checkpoints') if config else './checkpoints'
        self.checkpoint_manager = CheckpointManager(checkpoint_dir=checkpoint_dir)

        # Metrics
        self.metrics_tracker = MetricsTracker()
        self.best_accuracy = 0.0

        self.logger.info("Trainer initialized successfully")

    def train_epoch(self, train_loader: DataLoader, epoch: int) -> Dict[str, float]:
        """Train for one epoch"""
        self.model.train()
        self.metrics_tracker.reset()

        total_loss = AverageMeter('Loss')
        total_acc = AverageMeter('Accuracy')

        pbar = tqdm(train_loader, desc=f'Epoch {epoch}')

        for batch_idx, (data, target) in enumerate(pbar):
            data, target = data.to(self.device), target.to(self.device)

            # Forward pass
            self.optimizer.zero_grad()
            output = self.model(data)
            loss = self.loss_fn(output, target)

            # Backward pass
            loss.backward()

            # Synchronize gradients if distributed
            if self.synchronizer:
                self.synchronizer.synchronize_gradients()

            self.optimizer.step()

            # Metrics
            batch_accuracy = accuracy(output, target, topk=(1,))[0]
            total_loss.update(loss.item(), data.size(0))
            total_acc.update(batch_accuracy, data.size(0))

            # Update progress bar
            if (batch_idx + 1) % 10 == 0:
                pbar.set_postfix({'loss': total_loss.avg, 'acc': total_acc.avg / 100})

            # Log to tensorboard
            if (batch_idx + 1) % 100 == 0:
                step = epoch * len(train_loader) + batch_idx
                self.logger.log_scalar('train/loss', total_loss.avg, step)
                self.logger.log_scalar('train/accuracy', total_acc.avg / 100, step)

        return {
            'loss': total_loss.avg,
            'accuracy': total_acc.avg / 100,
        }

    @torch.no_grad()
    def validate(self, val_loader: DataLoader, epoch: int) -> Dict[str, float]:
        """Validate on validation set"""
        self.model.eval()
        self.metrics_tracker.reset()

        total_loss = AverageMeter('Loss')
        total_acc = AverageMeter('Accuracy')

        pbar = tqdm(val_loader, desc='Validation')

        for data, target in pbar:
            data, target = data.to(self.device), target.to(self.device)

            output = self.model(data)
            loss = self.loss_fn(output, target)

            batch_accuracy = accuracy(output, target, topk=(1,))[0]
            total_loss.update(loss.item(), data.size(0))
            total_acc.update(batch_accuracy, data.size(0))

            pbar.set_postfix({'loss': total_loss.avg, 'acc': total_acc.avg / 100})

        # Log to tensorboard
        self.logger.log_scalar('val/loss', total_loss.avg, epoch)
        self.logger.log_scalar('val/accuracy', total_acc.avg / 100, epoch)

        return {
            'loss': total_loss.avg,
            'accuracy': total_acc.avg / 100,
        }

    def fit(self, train_loader: DataLoader, val_loader: Optional[DataLoader] = None,
            num_epochs: int = 10) -> Dict[str, Any]:
        """Train the model"""
        self.logger.info(f"Starting training for {num_epochs} epochs")

        history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}

        for epoch in range(num_epochs):
            # Train
            train_metrics = self.train_epoch(train_loader, epoch)
            history['train_loss'].append(train_metrics['loss'])
            history['train_acc'].append(train_metrics['accuracy'])

            # Validate
            if val_loader is not None:
                val_metrics = self.validate(val_loader, epoch)
                history['val_loss'].append(val_metrics['loss'])
                history['val_acc'].append(val_metrics['accuracy'])

                self.logger.info(
                    f"Epoch {epoch}: Train Loss={train_metrics['loss']:.4f}, "
                    f"Train Acc={train_metrics['accuracy']:.4f}, "
                    f"Val Loss={val_metrics['loss']:.4f}, "
                    f"Val Acc={val_metrics['accuracy']:.4f}"
                )

                # Save best model
                if val_metrics['accuracy'] > self.best_accuracy:
                    self.best_accuracy = val_metrics['accuracy']
                    self.checkpoint_manager.save_best(
                        self.model, self.optimizer, {'epoch': epoch, **val_metrics}
                    )
                    self.logger.info(f"Best model saved with accuracy: {self.best_accuracy:.4f}")
            else:
                self.logger.info(
                    f"Epoch {epoch}: Train Loss={train_metrics['loss']:.4f}, "
                    f"Train Acc={train_metrics['accuracy']:.4f}"
                )

            # Save checkpoint
            if (epoch + 1) % 5 == 0:
                self.checkpoint_manager.save(
                    epoch, self.model, self.optimizer,
                    {'epoch': epoch, **train_metrics}
                )

        self.logger.info("Training finished")
        self.logger.close()

        return history
