"""Logging and monitoring module"""

import logging
import os
from pathlib import Path
from tensorboard.compat.tensorflow_stub import io as tb_io
from tensorboard.plugins.scalar import metadata as scalar_metadata
from torch.utils.tensorboard import SummaryWriter


class Logger:
    """Logger for training monitoring"""

    def __init__(self, log_dir: str = './logs', name: str = 'training'):
        """Initialize logger"""
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        # Setup Python logger
        self.logger = logging.getLogger(name)
        self.logger.setLevel(logging.INFO)

        # Remove existing handlers
        self.logger.handlers.clear()

        # File handler
        log_file = self.log_dir / f'{name}.log'
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(logging.INFO)

        # Console handler
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)

        # Formatter
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        file_handler.setFormatter(formatter)
        console_handler.setFormatter(formatter)

        self.logger.addHandler(file_handler)
        self.logger.addHandler(console_handler)

        # TensorBoard writer
        self.writer = SummaryWriter(str(self.log_dir))

    def info(self, message: str) -> None:
        """Log info message"""
        self.logger.info(message)

    def warning(self, message: str) -> None:
        """Log warning message"""
        self.logger.warning(message)

    def error(self, message: str) -> None:
        """Log error message"""
        self.logger.error(message)

    def debug(self, message: str) -> None:
        """Log debug message"""
        self.logger.debug(message)

    def log_scalar(self, tag: str, value: float, step: int) -> None:
        """Log scalar value to TensorBoard"""
        self.writer.add_scalar(tag, value, step)

    def log_histogram(self, tag: str, values, step: int) -> None:
        """Log histogram to TensorBoard"""
        self.writer.add_histogram(tag, values, step)

    def log_text(self, tag: str, text: str, step: int) -> None:
        """Log text to TensorBoard"""
        self.writer.add_text(tag, text, step)

    def log_image(self, tag: str, img_tensor, step: int) -> None:
        """Log image to TensorBoard"""
        self.writer.add_image(tag, img_tensor, step)

    def flush(self) -> None:
        """Flush TensorBoard writer"""
        self.writer.flush()

    def close(self) -> None:
        """Close logger"""
        self.writer.close()


class MetricsTracker:
    """Track training metrics"""

    def __init__(self):
        """Initialize metrics tracker"""
        self.metrics = {}

    def update(self, metric_name: str, value: float, n: int = 1) -> None:
        """Update metric value (running average)"""
        if metric_name not in self.metrics:
            self.metrics[metric_name] = {'sum': 0, 'count': 0}

        self.metrics[metric_name]['sum'] += value * n
        self.metrics[metric_name]['count'] += n

    def get(self, metric_name: str) -> float:
        """Get average metric value"""
        if metric_name not in self.metrics or self.metrics[metric_name]['count'] == 0:
            return 0.0
        return self.metrics[metric_name]['sum'] / self.metrics[metric_name]['count']

    def reset(self) -> None:
        """Reset all metrics"""
        self.metrics = {}

    def get_all(self) -> dict:
        """Get all metrics"""
        return {k: self.get(k) for k in self.metrics}

    def __repr__(self) -> str:
        """String representation"""
        return str(self.get_all())
