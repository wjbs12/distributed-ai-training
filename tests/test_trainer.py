"""Tests for trainer"""

import unittest
import torch
import torch.nn as nn
import torch.optim as optim
from src.training.trainer import Trainer
from src.training.loss_fn import get_loss_fn
from src.data.dataloader import create_dummy_loaders
from src.models.resnet import resnet18


class TestTrainer(unittest.TestCase):
    """Test trainer functionality"""

    def setUp(self):
        """Set up test fixtures"""
        self.device = torch.device('cpu')
        self.model = resnet18(num_classes=10).to(self.device)
        self.optimizer = optim.SGD(self.model.parameters(), lr=0.01)
        self.loss_fn = get_loss_fn('crossentropy', num_classes=10)

    def test_trainer_initialization(self):
        """Test trainer initialization"""
        trainer = Trainer(self.model, self.optimizer, self.loss_fn, self.device)
        self.assertIsNotNone(trainer)
        self.assertEqual(trainer.device, self.device)

    def test_single_epoch_training(self):
        """Test training for single epoch"""
        trainer = Trainer(self.model, self.optimizer, self.loss_fn, self.device)

        # Create dummy data loader
        data_loader = create_dummy_loaders(num_samples=64, batch_size=16)
        train_loader = data_loader.get_train_loader()

        metrics = trainer.train_epoch(train_loader, epoch=0)

        self.assertIn('loss', metrics)
        self.assertIn('accuracy', metrics)
        self.assertGreater(metrics['loss'], 0)

    def test_validation(self):
        """Test validation"""
        trainer = Trainer(self.model, self.optimizer, self.loss_fn, self.device)

        # Create dummy data loader
        data_loader = create_dummy_loaders(num_samples=64, batch_size=16)
        val_loader = data_loader.get_val_loader()

        metrics = trainer.validate(val_loader, epoch=0)

        self.assertIn('loss', metrics)
        self.assertIn('accuracy', metrics)

    def test_full_training(self):
        """Test full training loop"""
        trainer = Trainer(self.model, self.optimizer, self.loss_fn, self.device)

        # Create dummy data loaders
        data_loader = create_dummy_loaders(num_samples=64, batch_size=16)
        train_loader = data_loader.get_train_loader()
        val_loader = data_loader.get_val_loader()

        # Train for 2 epochs
        history = trainer.fit(train_loader, val_loader, num_epochs=2)

        self.assertIn('train_loss', history)
        self.assertIn('train_acc', history)
        self.assertIn('val_loss', history)
        self.assertIn('val_acc', history)

        self.assertEqual(len(history['train_loss']), 2)
        self.assertEqual(len(history['val_acc']), 2)


if __name__ == '__main__':
    unittest.main()
