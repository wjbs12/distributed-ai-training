#!/usr/bin/env python3
"""Evaluation script"""

import torch
import argparse
from pathlib import Path

from src.utils.config import load_config
from src.utils.helpers import set_seed
from src.models.model_utils import create_model
from src.data.dataloader import create_cifar10_loaders, create_dummy_loaders
from src.training.loss_fn import get_loss_fn
from src.training.trainer import Trainer
from src.inference import Inference


def main(args):
    """Main evaluation function"""
    # Load configuration
    config = load_config(args.config, default_config_path='config/default_config.yaml')

    # Set seed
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

    # Load checkpoint
    if not args.checkpoint:
        raise ValueError("Please specify a checkpoint path with --checkpoint")

    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    print(f"Loading checkpoint from {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)

    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)

    # Create data loaders
    dataset = config.get('data.dataset', 'cifar10').lower()
    batch_size = config.get('training.batch_size', 32)
    num_workers = config.get('data.num_workers', 4)

    if dataset == 'cifar10':
        data_loader_module = create_cifar10_loaders(
            batch_size=batch_size,
            num_workers=num_workers,
            augment=False
        )
    elif dataset == 'dummy':
        data_loader_module = create_dummy_loaders(batch_size=batch_size, num_classes=num_classes)
    else:
        raise ValueError(f"Unknown dataset: {dataset}")

    test_loader = data_loader_module.get_test_loader()
    if test_loader is None:
        test_loader = data_loader_module.get_val_loader()

    # Create loss function
    loss_fn = get_loss_fn('crossentropy', num_classes=num_classes)

    # Create optimizer (dummy, just for trainer)
    import torch.optim as optim
    optimizer = optim.SGD(model.parameters(), lr=0.001)

    # Create trainer for evaluation
    trainer = Trainer(model, optimizer, loss_fn, device, config=config.to_dict())

    # Evaluate
    print("Evaluating on test set...")
    metrics = trainer.validate(test_loader, epoch=0)

    print("\nEvaluation Results:")
    print(f"Loss: {metrics['loss']:.4f}")
    print(f"Accuracy: {metrics['accuracy']:.4f}")

    return metrics


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Evaluate model')
    parser.add_argument('--config', type=str, default=None,
                        help='Path to configuration file')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to model checkpoint')
    parser.add_argument('--dataset', type=str, default='cifar10',
                        help='Dataset to evaluate on')

    args = parser.parse_args()
    main(args)
