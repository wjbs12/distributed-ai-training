#!/usr/bin/env python3
"""Distributed training script for multi-GPU training"""

import torch
import torch.nn as nn
import torch.optim as optim
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
import argparse
import os

from src.utils.config import load_config
from src.utils.helpers import set_seed
from src.models.model_utils import create_model
from src.data.dataloader import create_cifar10_loaders
from src.training.loss_fn import get_loss_fn
from src.training.trainer import Trainer


def setup_distributed():
    """Setup distributed training environment"""
    if not torch.cuda.is_available():
        print("CUDA not available for distributed training")
        return False

    # Get rank from environment variables
    rank = int(os.environ.get('RANK', 0))
    world_size = int(os.environ.get('WORLD_SIZE', 1))
    master_addr = os.environ.get('MASTER_ADDR', 'localhost')
    master_port = os.environ.get('MASTER_PORT', '29500')

    # Initialize process group
    dist.init_process_group(
        backend='nccl',
        init_method='env://',
        world_size=world_size,
        rank=rank
    )

    # Set device
    torch.cuda.set_device(rank % torch.cuda.device_count())

    return True


def cleanup_distributed():
    """Cleanup distributed training"""
    dist.destroy_process_group()


def main(args):
    """Main distributed training function"""
    # Setup distributed training
    is_distributed = setup_distributed()

    rank = int(os.environ.get('RANK', 0))
    world_size = int(os.environ.get('WORLD_SIZE', 1))

    # Only log from rank 0
    is_main = rank == 0

    if is_main:
        print(f"Distributed training with {world_size} processes")

    # Load configuration
    config = load_config(args.config, default_config_path='config/default_config.yaml')

    # Set seed for reproducibility
    seed = config.get('seed', 42)
    set_seed(seed)

    # Get device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    if is_main:
        print(f"Using device: {device}")

    # Create model
    model_name = config.get('model.name', 'resnet18')
    num_classes = config.get('model.num_classes', 10)
    model = create_model(model_name, num_classes=num_classes)
    model = model.to(device)

    # Wrap model with DDP
    if is_distributed:
        model = DDP(model, device_ids=[rank % torch.cuda.device_count()])

    if is_main:
        print(f"Created model: {model_name}")

    # Create optimizer
    optimizer_config = config.get('optimizer', {})
    optimizer_name = optimizer_config.get('name', 'sgd').lower()
    lr = optimizer_config.get('lr', config.get('training.learning_rate', 0.001))

    if optimizer_name == 'sgd':
        optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=1e-4)
    elif optimizer_name == 'adam':
        optimizer = optim.Adam(model.parameters(), lr=lr)
    else:
        raise ValueError(f"Unknown optimizer: {optimizer_name}")

    # Create loss function
    loss_fn = get_loss_fn('crossentropy', num_classes=num_classes)

    # Create data loaders with distributed sampling
    batch_size = config.get('training.batch_size', 32)
    num_workers = config.get('data.num_workers', 4)

    data_loader_module = create_cifar10_loaders(
        batch_size=batch_size,
        num_workers=num_workers,
        augment=config.get('data.augment', True),
        rank=rank,
        world_size=world_size
    )

    train_loader = data_loader_module.get_train_loader()
    val_loader = data_loader_module.get_val_loader()

    if is_main:
        print(f"Data loaders created. Train batches: {len(train_loader)}")

    # Create trainer
    trainer = Trainer(model, optimizer, loss_fn, device, config=config.to_dict())

    # Train
    num_epochs = config.get('training.num_epochs', 10)
    history = trainer.fit(train_loader, val_loader, num_epochs=num_epochs)

    if is_main:
        print("\nDistributed training completed!")
        print(f"Best validation accuracy: {trainer.best_accuracy:.4f}")

    # Cleanup
    if is_distributed:
        cleanup_distributed()

    return history


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Distributed training script')
    parser.add_argument('--config', type=str, default=None,
                        help='Path to configuration file')
    parser.add_argument('--model', type=str, default='resnet18',
                        help='Model architecture')
    parser.add_argument('--epochs', type=int, default=10,
                        help='Number of epochs')
    parser.add_argument('--batch-size', type=int, default=32,
                        help='Batch size')
    parser.add_argument('--lr', type=float, default=0.001,
                        help='Learning rate')

    args = parser.parse_args()
    main(args)
