"""Tests for utility functions"""

import unittest
import torch
import tempfile
from pathlib import Path
from src.utils.config import Config, load_config
from src.utils.helpers import set_seed, accuracy, AverageMeter
from src.utils.checkpoint import CheckpointManager
from src.models.resnet import resnet18


class TestConfig(unittest.TestCase):
    """Test configuration management"""

    def test_config_creation(self):
        """Test creating config from dict"""
        config_dict = {'model': {'name': 'resnet18'}, 'training': {'epochs': 10}}
        config = Config.from_dict(config_dict)

        self.assertEqual(config.get('model.name'), 'resnet18')
        self.assertEqual(config.get('training.epochs'), 10)

    def test_config_get_set(self):
        """Test getting and setting config values"""
        config = Config({})
        config.set('model.depth', 18)
        self.assertEqual(config.get('model.depth'), 18)

    def test_config_yaml(self):
        """Test YAML config save and load"""
        with tempfile.TemporaryDirectory() as tmpdir:
            config_path = Path(tmpdir) / 'config.yaml'

            # Save config
            config = Config({'model': {'name': 'resnet18'}})
            config.to_yaml(str(config_path))

            # Load config
            loaded_config = Config.from_yaml(str(config_path))
            self.assertEqual(loaded_config.get('model.name'), 'resnet18')


class TestHelpers(unittest.TestCase):
    """Test helper functions"""

    def test_set_seed(self):
        """Test seed setting"""
        set_seed(42)

        # Generate random numbers
        x1 = torch.randn(5)

        # Reset seed
        set_seed(42)
        x2 = torch.randn(5)

        # Should be identical
        torch.testing.assert_close(x1, x2)

    def test_accuracy(self):
        """Test accuracy computation"""
        logits = torch.randn(10, 5)
        targets = torch.randint(0, 5, (10,))

        acc_top1 = accuracy(logits, targets, topk=(1,))
        self.assertIsInstance(acc_top1, list)
        self.assertEqual(len(acc_top1), 1)
        self.assertGreaterEqual(acc_top1[0], 0)
        self.assertLessEqual(acc_top1[0], 100)

    def test_accuracy_top_k(self):
        """Test top-k accuracy"""
        logits = torch.randn(10, 5)
        targets = torch.randint(0, 5, (10,))

        acc_top1, acc_top2 = accuracy(logits, targets, topk=(1, 2))
        self.assertGreaterEqual(acc_top2, acc_top1)

    def test_average_meter(self):
        """Test average meter"""
        meter = AverageMeter('test')

        meter.update(10, n=1)
        meter.update(20, n=1)

        self.assertEqual(meter.avg, 15)
        self.assertEqual(meter.val, 20)

    def test_average_meter_weighted(self):
        """Test weighted average meter"""
        meter = AverageMeter('test')

        meter.update(10, n=2)
        meter.update(20, n=1)

        # (10*2 + 20*1) / 3 = 40/3
        expected = 40 / 3
        self.assertAlmostEqual(meter.avg, expected, places=5)


class TestCheckpoint(unittest.TestCase):
    """Test checkpoint management"""

    def test_save_load_checkpoint(self):
        """Test saving and loading checkpoints"""
        with tempfile.TemporaryDirectory() as tmpdir:
            model = resnet18(num_classes=10)
            optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

            manager = CheckpointManager(checkpoint_dir=tmpdir)

            # Save checkpoint
            metrics = {'loss': 0.5, 'accuracy': 0.95}
            path = manager.save(epoch=0, model=model, optimizer=optimizer, metrics=metrics)

            # Load checkpoint
            loaded_metrics = manager.load(model, optimizer, path)

            self.assertEqual(loaded_metrics['epoch'], 0)
            self.assertEqual(loaded_metrics['metrics']['loss'], 0.5)

    def test_save_best_checkpoint(self):
        """Test saving best checkpoint"""
        with tempfile.TemporaryDirectory() as tmpdir:
            model = resnet18(num_classes=10)
            optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

            manager = CheckpointManager(checkpoint_dir=tmpdir)

            metrics = {'accuracy': 0.95}
            manager.save_best(model, optimizer, metrics)

            # Verify best_model.pt exists
            best_path = Path(tmpdir) / 'best_model.pt'
            self.assertTrue(best_path.exists())

    def test_list_checkpoints(self):
        """Test listing checkpoints"""
        with tempfile.TemporaryDirectory() as tmpdir:
            model = resnet18(num_classes=10)
            optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

            manager = CheckpointManager(checkpoint_dir=tmpdir)

            # Save multiple checkpoints
            for i in range(3):
                manager.save(epoch=i, model=model, optimizer=optimizer, metrics={})

            checkpoints = manager.list_checkpoints()
            self.assertEqual(len(checkpoints), 3)


if __name__ == '__main__':
    unittest.main()
