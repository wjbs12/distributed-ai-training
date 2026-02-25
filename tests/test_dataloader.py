"""Tests for data loading"""

import unittest
import torch
from src.data.datasets import load_cifar10, DummyDataset
from src.data.dataloader import create_dummy_loaders


class TestDatasets(unittest.TestCase):
    """Test dataset implementations"""

    def test_dummy_dataset(self):
        """Test dummy dataset"""
        dataset = DummyDataset(num_samples=100, num_classes=10)
        self.assertEqual(len(dataset), 100)

        x, y = dataset[0]
        self.assertEqual(x.shape, (3, 32, 32))
        self.assertIsInstance(y, int)
        self.assertGreaterEqual(y, 0)
        self.assertLess(y, 10)

    def test_dummy_dataset_custom_size(self):
        """Test dummy dataset with custom input size"""
        dataset = DummyDataset(num_samples=50, input_size=(1, 28, 28), num_classes=5)
        self.assertEqual(len(dataset), 50)

        x, y = dataset[0]
        self.assertEqual(x.shape, (1, 28, 28))
        self.assertLess(y, 5)


class TestDataLoaders(unittest.TestCase):
    """Test data loaders"""

    def test_dummy_dataloader_creation(self):
        """Test creating dummy data loaders"""
        data_loader = create_dummy_loaders(num_samples=100, batch_size=32)

        train_loader = data_loader.get_train_loader()
        val_loader = data_loader.get_val_loader()

        self.assertIsNotNone(train_loader)
        self.assertIsNotNone(val_loader)

    def test_dummy_dataloader_iteration(self):
        """Test iterating through dummy data loader"""
        data_loader = create_dummy_loaders(num_samples=100, batch_size=32)
        train_loader = data_loader.get_train_loader()

        batch_count = 0
        for x, y in train_loader:
            batch_count += 1
            self.assertEqual(x.shape[0] <= 32, True)
            self.assertEqual(y.shape[0], x.shape[0])

        self.assertGreater(batch_count, 0)

    def test_dataloader_batch_size(self):
        """Test data loader batch sizes"""
        data_loader = create_dummy_loaders(num_samples=100, batch_size=16)
        train_loader = data_loader.get_train_loader()

        for x, y in train_loader:
            self.assertLessEqual(x.shape[0], 16)
            break


if __name__ == '__main__':
    unittest.main()
