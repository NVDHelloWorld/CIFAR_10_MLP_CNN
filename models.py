"""Model definitions with matched ~273k parameter budgets and a high-capacity MLP for Q1(b)."""

import torch
import torch.nn as nn


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class MLPBaseline(nn.Module):
    """3-hidden-layer MLP without BatchNorm or Dropout (~100,778 params)."""

    def __init__(self, hidden: int = 32, num_classes: int = 10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(3072, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x):
        return self.net(x)


class MLPReg(nn.Module):
    """3-hidden-layer MLP with BatchNorm1d and Dropout(0.2) (~100,970 params)."""

    def __init__(self, hidden: int = 32, dropout: float = 0.2, num_classes: int = 10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(3072, hidden),
            nn.BatchNorm1d(hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.BatchNorm1d(hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.BatchNorm1d(hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x):
        return self.net(x)


class MLPWideShallow(nn.Module):
    """1-hidden-layer wide MLP with BatchNorm1d and Dropout(0.2) (~101,815 params)."""

    def __init__(self, hidden: int = 33, dropout: float = 0.2, num_classes: int = 10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(3072, hidden),
            nn.BatchNorm1d(hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x):
        return self.net(x)


class CNNMatched(nn.Module):
    """4-stage CNN matched to ~98,032 params with 1 conv per stage + Global Average Pooling."""

    def __init__(self, dropout: float = 0.2, num_classes: int = 10):
        super().__init__()
        self.features = nn.Sequential(
            # Stage 1: 32x32 -> 16x16
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # Stage 2: 16x16 -> 8x8
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # Stage 3: 8x8 -> 4x4
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # Stage 4: 4x4 -> 1x1
            nn.Conv2d(64, 126, kernel_size=3, padding=1),
            nn.BatchNorm2d(126),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(126, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


class MLPHighCap(nn.Module):
    """High-capacity MLP (3072 -> 512 -> 512 -> 10, ~1.84M params) for Q1(b) memorization."""

    def __init__(self, hidden: int = 512, num_classes: int = 10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(3072, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x):
        return self.net(x)
