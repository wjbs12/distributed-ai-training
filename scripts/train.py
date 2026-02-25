#!/usr/bin/env python3
"""Main training script"""

import torch
import torch.optim as optim
import argparse
from pathlib import Path

from src.utils.config import load_config
from src.utils.helpers import set_seed
from src.models.model_utils import create_model
from src.data.dataloader import create_cifar10_loaders, create_dummy_loaders
from src.training.loss_fn import get_loss_fn
from src.training.trainer import Trainer


def main(args):
    """Main training function"""
    # Load configuration
    config = load_config(args.config, default_config_path='config/default_config.yaml')

    # Set seed for reproducibility
    seed = config.get('seed', 42)
    set_seed(seed)

    # Get device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Create model
    model_name = config.get('model.name', 'resnet18')
    num_classes = config.get('model.num_classes', 10)
    model = create_model(model_name, num_classes=num_classes)
    model = model.to(device)

    print(f"Created model: {model_name}")
    print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")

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

    # Create data loaders
    dataset = config.get('data.dataset', 'cifar10').lower()
    batch_size = config.get('training.batch_size', 32)
    num_workers = config.get('data.num_workers', 4)

    if dataset == 'cifar10':
        data_loader_module = create_cifar10_loaders(
            batch_size=batch_size,
            num_workers=num_workers,
            augment=config.get('data.augment', True)
        )
    elif dataset == 'dummy':
        data_loader_module = create_dummy_loaders(
            batch_size=batch_size,
            num_classes=num_classes
        )
    else:
        raise ValueError(f"Unknown dataset: {dataset}")

    train_loader = data_loader_module.get_train_loader()
    val_loader = data_loader_module.get_val_loader()

    print(f"Data loaders created. Train: {len(train_loader)}, Val: {len(val_loader) if val_loader else 0}")

    # Create trainer
    trainer = Trainer(model, optimizer, loss_fn, device, config=config.to_dict())

    # Train
    num_epochs = config.get('training.num_epochs', 10)
    history = trainer.fit(train_loader, val_loader, num_epochs=num_epochs)

    print("\nTraining completed!")
    print(f"Best validation accuracy: {trainer.best_accuracy:.4f}")

    return history


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train distributed AI model')
    parser.add_argument('--config', type=str, default=None,
                        help='Path to configuration file')
    parser.add_argument('--dataset', type=str, default='cifar10',
                        choices=['cifar10', 'mnist', 'dummy'],
                        help='Dataset to use')
    parser.add_argument('--model', type=str, default='resnet18',
                        help='Model architecture')
    parser.add_argument('--epochs', type=int, default=10,
                        help='Number of epochs')
    parser.add_argument('--batch-size', type=int, default=32,
                        help='Batch size')
    parser.add_argument('--lr', type=float, default=0.001,
                        help='Learning rate')
    parser.add_argument('--device', type=str, default='auto',
                        choices=['auto', 'cpu', 'cuda'],
                        help='Device to use')

    args = parser.parse_args()
    main(args)
