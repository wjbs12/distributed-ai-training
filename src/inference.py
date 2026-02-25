"""Inference module"""

import torch
import torch.nn as nn
from typing import Tuple, Optional
from pathlib import Path


class Inference:
    """Inference class for model prediction"""

    def __init__(self, model: nn.Module, device: torch.device = None):
        """Initialize inference"""
        if device is None:
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        self.device = device
        self.model = model.to(device)
        self.model.eval()

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Predict on input"""
        x = x.to(self.device)
        with torch.no_grad():
            output = self.model(x)
        return output

    def predict_batch(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Predict on batch and return logits and predictions"""
        logits = self.predict(x)
        _, predictions = logits.max(dim=1)
        return logits, predictions

    def predict_with_confidence(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Predict and return predictions with confidence scores"""
        logits = self.predict(x)
        probabilities = torch.softmax(logits, dim=1)
        confidences, predictions = probabilities.max(dim=1)
        return predictions, confidences

    def load_checkpoint(self, checkpoint_path: str) -> None:
        """Load model from checkpoint"""
        checkpoint_path = Path(checkpoint_path)
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        # Handle different checkpoint formats
        if 'model_state_dict' in checkpoint:
            self.model.load_state_dict(checkpoint['model_state_dict'])
        else:
            # Assume it's just the state dict
            self.model.load_state_dict(checkpoint)

        print(f"Model loaded from {checkpoint_path}")

    @staticmethod
    def create_from_checkpoint(model: nn.Module, checkpoint_path: str,
                               device: Optional[torch.device] = None) -> 'Inference':
        """Create inference instance from checkpoint"""
        inference = Inference(model, device)
        inference.load_checkpoint(checkpoint_path)
        return inference
