"""Tests for model implementations"""

import unittest
import torch
from src.models.resnet import resnet18, resnet34, resnet50
from src.models.model_utils import create_model, count_parameters


class TestResNetModels(unittest.TestCase):
    """Test ResNet models"""

    def test_resnet18_forward(self):
        """Test ResNet18 forward pass"""
        model = resnet18(num_classes=10)
        x = torch.randn(2, 3, 32, 32)
        y = model(x)
        self.assertEqual(y.shape, (2, 10))

    def test_resnet34_forward(self):
        """Test ResNet34 forward pass"""
        model = resnet34(num_classes=10)
        x = torch.randn(2, 3, 32, 32)
        y = model(x)
        self.assertEqual(y.shape, (2, 10))

    def test_resnet50_forward(self):
        """Test ResNet50 forward pass"""
        model = resnet50(num_classes=10)
        x = torch.randn(2, 3, 32, 32)
        y = model(x)
        self.assertEqual(y.shape, (2, 10))

    def test_model_creation(self):
        """Test model creation via factory"""
        model = create_model('resnet18', num_classes=10)
        self.assertIsNotNone(model)
        x = torch.randn(2, 3, 32, 32)
        y = model(x)
        self.assertEqual(y.shape, (2, 10))

    def test_parameter_count(self):
        """Test parameter counting"""
        model = resnet18(num_classes=10)
        params = count_parameters(model)
        self.assertGreater(params, 0)
        print(f"ResNet18 parameters: {params:,}")

    def test_different_input_sizes(self):
        """Test with different input sizes"""
        model = resnet18(num_classes=10)

        # Test with CIFAR-10 size
        x = torch.randn(4, 3, 32, 32)
        y = model(x)
        self.assertEqual(y.shape, (4, 10))

    def test_gradient_flow(self):
        """Test gradient flow through model"""
        model = resnet18(num_classes=10)
        x = torch.randn(2, 3, 32, 32, requires_grad=True)
        y = model(x)
        loss = y.sum()
        loss.backward()

        # Check gradients exist
        for param in model.parameters():
            if param.requires_grad:
                self.assertIsNotNone(param.grad)


class TestModelUtils(unittest.TestCase):
    """Test model utility functions"""

    def test_model_registry(self):
        """Test model registry"""
        from src.models.model_utils import get_model_names
        names = get_model_names()
        self.assertIn('resnet18', names)
        self.assertIn('resnet34', names)

    def test_freeze_unfreeze(self):
        """Test freezing and unfreezing models"""
        from src.models.model_utils import freeze_model, unfreeze_model

        model = resnet18()

        # Check all trainable
        trainable = sum(p.requires_grad for p in model.parameters())
        self.assertGreater(trainable, 0)

        # Freeze
        freeze_model(model)
        trainable_after = sum(p.requires_grad for p in model.parameters())
        self.assertEqual(trainable_after, 0)

        # Unfreeze
        unfreeze_model(model)
        trainable_again = sum(p.requires_grad for p in model.parameters())
        self.assertEqual(trainable_again, trainable)


if __name__ == '__main__':
    unittest.main()
