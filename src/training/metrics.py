"""Metrics module"""

import torch
from typing import List, Tuple


class Accuracy:
    """Accuracy metric"""

    def __init__(self, topk: Tuple[int] = (1,)):
        """Initialize accuracy metric"""
        self.topk = topk
        self.correct = {k: 0 for k in topk}
        self.total = 0

    def update(self, logits: torch.Tensor, targets: torch.Tensor) -> None:
        """Update accuracy"""
        batch_size = targets.size(0)
        self.total += batch_size

        _, predictions = logits.topk(max(self.topk), dim=1, largest=True, sorted=True)

        for k in self.topk:
            correct_k = predictions[:, :k].eq(targets.view(-1, 1).expand_as(predictions[:, :k])).any(dim=1).sum().item()
            self.correct[k] += correct_k

    def compute(self, k: int = 1) -> float:
        """Get accuracy for top-k"""
        if self.total == 0:
            return 0.0
        return self.correct[k] / self.total

    def reset(self) -> None:
        """Reset metric"""
        self.correct = {k: 0 for k in self.topk}
        self.total = 0

    def get_all(self) -> dict:
        """Get all accuracies"""
        return {f'top{k}': self.compute(k) for k in self.topk}


class Precision:
    """Precision metric"""

    def __init__(self, num_classes: int):
        """Initialize precision metric"""
        self.num_classes = num_classes
        self.tp = [0] * num_classes
        self.fp = [0] * num_classes

    def update(self, logits: torch.Tensor, targets: torch.Tensor) -> None:
        """Update precision"""
        _, predictions = logits.max(dim=1)

        for i in range(self.num_classes):
            pred_mask = predictions == i
            target_mask = targets == i

            self.tp[i] += (pred_mask & target_mask).sum().item()
            self.fp[i] += (pred_mask & ~target_mask).sum().item()

    def compute(self, class_id: int = None) -> float:
        """Get precision"""
        if class_id is None:
            # Macro precision
            precisions = []
            for i in range(self.num_classes):
                if self.tp[i] + self.fp[i] > 0:
                    precisions.append(self.tp[i] / (self.tp[i] + self.fp[i]))
            return sum(precisions) / len(precisions) if precisions else 0.0
        else:
            if self.tp[class_id] + self.fp[class_id] == 0:
                return 0.0
            return self.tp[class_id] / (self.tp[class_id] + self.fp[class_id])

    def reset(self) -> None:
        """Reset metric"""
        self.tp = [0] * self.num_classes
        self.fp = [0] * self.num_classes


class Recall:
    """Recall metric"""

    def __init__(self, num_classes: int):
        """Initialize recall metric"""
        self.num_classes = num_classes
        self.tp = [0] * num_classes
        self.fn = [0] * num_classes

    def update(self, logits: torch.Tensor, targets: torch.Tensor) -> None:
        """Update recall"""
        _, predictions = logits.max(dim=1)

        for i in range(self.num_classes):
            pred_mask = predictions == i
            target_mask = targets == i

            self.tp[i] += (pred_mask & target_mask).sum().item()
            self.fn[i] += (~pred_mask & target_mask).sum().item()

    def compute(self, class_id: int = None) -> float:
        """Get recall"""
        if class_id is None:
            # Macro recall
            recalls = []
            for i in range(self.num_classes):
                if self.tp[i] + self.fn[i] > 0:
                    recalls.append(self.tp[i] / (self.tp[i] + self.fn[i]))
            return sum(recalls) / len(recalls) if recalls else 0.0
        else:
            if self.tp[class_id] + self.fn[class_id] == 0:
                return 0.0
            return self.tp[class_id] / (self.tp[class_id] + self.fn[class_id])

    def reset(self) -> None:
        """Reset metric"""
        self.tp = [0] * self.num_classes
        self.fn = [0] * self.num_classes
