#!/usr/bin/env python3
"""Demo script to verify project structure and imports"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

def test_imports():
    """Test if all modules can be imported"""
    print("Testing module imports...")

    try:
        # Test utility imports
        from utils.config import Config, load_config
        print("[OK] Config module imported successfully")

        from utils.helpers import set_seed, AverageMeter
        print("[OK] Helpers module imported successfully")

        from utils.checkpoint import CheckpointManager
        print("[OK] Checkpoint module imported successfully")

        from utils.logger import Logger, MetricsTracker
        print("[OK] Logger module imported successfully")

        # Test model imports (only structure, not loading weights)
        from models.base_model import BaseModel
        print("[OK] Base model imported successfully")

        from models.model_utils import MODEL_REGISTRY, create_model, get_model_names
        print("[OK] Model utils imported successfully")
        print(f"  Available models: {get_model_names()}")

        # Test data imports
        from data.datasets import DummyDataset, get_cifar10_transforms
        print("[OK] Datasets module imported successfully")

        from data.dataloader import DistributedDataLoader, create_dummy_loaders
        print("[OK] Dataloader module imported successfully")

        # Test distributed imports
        from distributed.communicator import DistributedCommunicator
        print("[OK] Communicator module imported successfully")

        from distributed.synchronizer import Synchronizer
        print("[OK] Synchronizer module imported successfully")

        # Test training imports
        from training.loss_fn import get_loss_fn
        print("[OK] Loss function module imported successfully")

        from training.metrics import Accuracy, Precision, Recall
        print("[OK] Metrics module imported successfully")

        # Test inference
        from inference import Inference
        print("[OK] Inference module imported successfully")

        return True

    except Exception as e:
        print(f"[FAIL] Import failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def print_project_structure():
    """Print project structure"""
    print("\n" + "="*60)
    print("PROJECT STRUCTURE")
    print("="*60)

    base_path = Path(__file__).parent
    ignore_dirs = {'.git', '__pycache__', '.pytest_cache', 'logs', 'checkpoints', 'data'}

    def print_tree(path, prefix="", is_last=True):
        """Recursively print directory tree"""
        if path.name in ignore_dirs:
            return

        connector = "└── " if is_last else "├── "
        print(f"{prefix}{connector}{path.name}")

        if path.is_dir() and path.name not in ignore_dirs:
            extension = "    " if is_last else "│   "
            items = sorted([p for p in path.iterdir() if p.name not in ignore_dirs])
            for i, item in enumerate(items):
                is_last_item = i == len(items) - 1
                print_tree(item, prefix + extension, is_last_item)

    print_tree(base_path)


def main():
    """Main demo function"""
    print("="*60)
    print("DISTRIBUTED AI TRAINING FRAMEWORK - VERIFICATION DEMO")
    print("="*60)
    print()

    # Print project structure
    print_project_structure()

    print()
    print("="*60)
    print("MODULE IMPORTS TEST")
    print("="*60)
    print()

    success = test_imports()

    print()
    print("="*60)
    if success:
        print("[PASS] ALL CHECKS PASSED!")
        print("="*60)
        print()
        print("To start training, first install dependencies:")
        print("  pip install -r requirements.txt")
        print()
        print("Then run:")
        print("  python scripts/train.py --dataset dummy --epochs 2")
        print()
        print("For distributed training:")
        print("  torchrun --nproc_per_node=2 scripts/train_distributed.py --dataset dummy")
    else:
        print("[FAIL] SOME CHECKS FAILED")
        print("="*60)

    return 0 if success else 1


if __name__ == '__main__':
    sys.exit(main())
