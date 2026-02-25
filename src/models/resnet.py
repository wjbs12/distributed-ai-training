"""ResNet implementation with model parallelism support"""

import torch
import torch.nn as nn
from .base_model import BaseModel
from typing import List, Optional


class BasicBlock(nn.Module):
    """Basic residual block"""
    expansion = 1

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        """Initialize basic block"""
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass"""
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = out + self.shortcut(x)
        out = self.relu(out)
        return out


class BottleneckBlock(nn.Module):
    """Bottleneck residual block"""
    expansion = 4

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        """Initialize bottleneck block"""
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.conv3 = nn.Conv2d(out_channels, out_channels * self.expansion, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels * self.expansion)
        self.relu = nn.ReLU(inplace=True)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels * self.expansion:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels * self.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels * self.expansion)
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass"""
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        out = out + self.shortcut(x)
        out = self.relu(out)
        return out


class ResNet(BaseModel):
    """ResNet model with optional model parallelism"""

    def __init__(self, block_type: str, num_blocks: List[int], num_classes: int = 10,
                 in_channels: int = 3, num_partitions: int = 1):
        """Initialize ResNet"""
        super().__init__(num_classes)

        self.in_channels = 64
        self.num_partitions = num_partitions

        # Choose block type
        if block_type == 'basic':
            block = BasicBlock
        elif block_type == 'bottleneck':
            block = BottleneckBlock
        else:
            raise ValueError(f"Unknown block type: {block_type}")

        # Initial convolution layer
        self.conv1 = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        # Residual layers
        self.layer1 = self._make_layer(block, 64, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 128, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 256, num_blocks[2], stride=2)
        self.layer4 = self._make_layer(block, 512, num_blocks[3], stride=2)

        # Global average pooling and classification layer
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * block.expansion, num_classes)

        # Initialize weights
        self._init_weights()

    def _make_layer(self, block, out_channels: int, num_blocks: int, stride: int = 1) -> nn.Sequential:
        """Create a residual layer"""
        layers = []
        layers.append(block(self.in_channels, out_channels, stride))
        self.in_channels = out_channels * block.expansion

        for _ in range(1, num_blocks):
            layers.append(block(self.in_channels, out_channels, stride=1))

        return nn.Sequential(*layers)

    def _init_weights(self) -> None:
        """Initialize weights"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass"""
        # Initial layers
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.maxpool(out)

        # Residual layers
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)

        # Global average pooling and classification
        out = self.avgpool(out)
        out = torch.flatten(out, 1)
        out = self.fc(out)

        return out

    def get_partitions(self) -> List[nn.Module]:
        """Get model partitions for model parallelism"""
        if self.num_partitions == 1:
            return [self]

        # Create partitions
        partitions = []

        # Partition 1: Initial conv + layer1
        part1 = nn.Sequential(
            self.conv1,
            self.bn1,
            self.relu,
            self.maxpool,
            self.layer1
        )
        partitions.append(part1)

        # Partition 2: layer2 + layer3
        if self.num_partitions >= 2:
            part2 = nn.Sequential(self.layer2, self.layer3)
            partitions.append(part2)

        # Partition 3: layer4 + classification
        if self.num_partitions >= 3:
            part3 = nn.Sequential(self.layer4, self.avgpool)
            partitions.append(part3)
            partitions.append(self.fc)

        return partitions[:self.num_partitions]


def resnet18(num_classes: int = 10, num_partitions: int = 1) -> ResNet:
    """Create ResNet-18 model"""
    return ResNet('basic', [2, 2, 2, 2], num_classes=num_classes, num_partitions=num_partitions)


def resnet34(num_classes: int = 10, num_partitions: int = 1) -> ResNet:
    """Create ResNet-34 model"""
    return ResNet('basic', [3, 4, 6, 3], num_classes=num_classes, num_partitions=num_partitions)


def resnet50(num_classes: int = 10, num_partitions: int = 1) -> ResNet:
    """Create ResNet-50 model"""
    return ResNet('bottleneck', [3, 4, 6, 3], num_classes=num_classes, num_partitions=num_partitions)


def resnet101(num_classes: int = 10, num_partitions: int = 1) -> ResNet:
    """Create ResNet-101 model"""
    return ResNet('bottleneck', [3, 4, 23, 3], num_classes=num_classes, num_partitions=num_partitions)
