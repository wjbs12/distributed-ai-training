"""Tests for distributed training"""

import unittest
import torch
from src.distributed.model_parallel import ModelParallelWrapper, split_model
from src.distributed.communicator import DistributedCommunicator
from src.models.resnet import resnet18


class TestModelParallel(unittest.TestCase):
    """Test model parallelism"""

    def test_model_parallel_wrapper_single_gpu(self):
        """Test model parallel wrapper with single GPU"""
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")

        model = resnet18(num_classes=10)
        device_ids = [0]

        wrapper = ModelParallelWrapper(model, device_ids)
        x = torch.randn(2, 3, 32, 32).to('cuda:0')

        output = wrapper.forward(x)
        self.assertEqual(output.shape, (2, 10))

    def test_model_state_dict(self):
        """Test getting and loading state dict"""
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")

        model = resnet18(num_classes=10)
        device_ids = [0]

        wrapper = ModelParallelWrapper(model, device_ids)
        state_dict = wrapper.state_dict()

        self.assertIsNotNone(state_dict)
        self.assertGreater(len(state_dict), 0)

    def test_train_eval_modes(self):
        """Test training and evaluation modes"""
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")

        model = resnet18(num_classes=10)
        device_ids = [0]

        wrapper = ModelParallelWrapper(model, device_ids)

        wrapper.train()
        # In train mode, dropout/batchnorm are active
        self.assertTrue(wrapper.model.training)

        wrapper.eval()
        # In eval mode, dropout/batchnorm are inactive
        self.assertFalse(wrapper.model.training)


class TestCommunicator(unittest.TestCase):
    """Test distributed communicator"""

    def test_communicator_initialization(self):
        """Test communicator initialization"""
        comm = DistributedCommunicator()
        self.assertIsNotNone(comm)
        self.assertFalse(comm.is_distributed())

    def test_get_rank_and_world_size(self):
        """Test getting rank and world size"""
        comm = DistributedCommunicator()

        # When not distributed
        self.assertEqual(comm.get_rank(), 0)
        self.assertEqual(comm.get_world_size(), 1)


if __name__ == '__main__':
    unittest.main()
