"""Compact multimodal convolutional network."""

from __future__ import annotations

import torch
from torch import nn

from .constants import CLASS_NAMES, SENSOR_FIELDS


class MultimodalRiskNet(nn.Module):
    def __init__(self, class_count: int = len(CLASS_NAMES), sensor_count: int = len(SENSOR_FIELDS)) -> None:
        super().__init__()
        self.image_encoder = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 48, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.sensor_encoder = nn.Sequential(
            nn.Linear(sensor_count, 16),
            nn.ReLU(),
            nn.Linear(16, 16),
            nn.ReLU(),
        )
        self.classifier = nn.Sequential(
            nn.Linear(48 * 4 * 4 + 16, 96),
            nn.ReLU(),
            nn.Dropout(p=0.20),
            nn.Linear(96, class_count),
        )

    def forward(self, images: torch.Tensor, sensors: torch.Tensor) -> torch.Tensor:
        image_features = self.image_encoder(images).flatten(start_dim=1)
        sensor_features = self.sensor_encoder(sensors)
        return self.classifier(torch.cat((image_features, sensor_features), dim=1))

