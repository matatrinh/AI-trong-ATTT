from __future__ import annotations

import torch
from torch import nn


class HttpCnn(nn.Module):
    def __init__(self, image_shape: tuple[int, int], output_dim: int = 1):
        super().__init__()
        height, width = image_shape

        # Phần feature extractor: nhận "ảnh" Bag-of-Words 1 kênh và học các
        # pattern token cục bộ. Với CAPEC, output_dim=14 nhãn.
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

        # Tự chạy một tensor giả qua phần convolution để biết kích thước sau
        # khi flatten. Nhờ vậy không phải tính tay theo vocab_size/image_width.
        with torch.no_grad():
            dummy = torch.zeros(1, 1, height, width)
            flattened_size = int(self.features(dummy).numel())

        # Phần classifier biến feature map thành logits. Logit là điểm thô,
        # chưa qua sigmoid/softmax.
        self.classifier = nn.Sequential(
            nn.Flatten(),
            # Dropout giúp giảm overfitting khi train trên tập nhỏ.
            nn.Dropout(0.25),
            nn.Linear(flattened_size, 128),
            nn.ReLU(),
            nn.Linear(128, output_dim),
        )
        self.image_shape = (height, width)
        self.output_dim = output_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.classifier(self.features(x))
        # Bản CSIC nhị phân cũ chỉ có output_dim=1 nên squeeze để loss nhận
        # tensor dạng (batch,). Với CAPEC multi-label thì giữ (batch, 14).
        if self.output_dim == 1:
            return logits.squeeze(1)
        return logits
