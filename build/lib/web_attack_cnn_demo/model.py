from __future__ import annotations

import torch
from torch import nn


class HttpCnn(nn.Module):
    def __init__(self, image_shape: tuple[int, int], output_dim: int = 1):
        super().__init__()
        height, width = image_shape
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        with torch.no_grad():
            dummy = torch.zeros(1, 1, height, width)
            flattened_size = int(self.features(dummy).numel())
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.25),
            nn.Linear(flattened_size, 128),
            nn.ReLU(),
            nn.Linear(128, output_dim),
        )
        self.image_shape = (height, width)
        self.output_dim = output_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.classifier(self.features(x))
        if self.output_dim == 1:
            return logits.squeeze(1)
        return logits
