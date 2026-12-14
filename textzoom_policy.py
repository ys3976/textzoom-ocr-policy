"""Predict the costs of four OCR-preprocessing actions."""

from pathlib import Path

import torch
from torch import nn


class CostPolicy(nn.Module):
    """Return STOP, contrast, denoise and deskew costs for the observed state."""

    def __init__(self, variant="visual"):
        super().__init__()
        if variant not in ("context", "visual"):
            raise ValueError(f"Unknown policy variant: {variant!r}")
        self.variant = variant
        self.register_buffer("nonstop_cost_discount", torch.tensor(0.0))
        input_width = 5
        if variant == "visual":
            blocks = []
            channels = 1
            for next_channels in (32, 64, 128):
                blocks.extend([
                    nn.Conv2d(channels, next_channels, 3, padding=1, bias=False),
                    nn.BatchNorm2d(next_channels), nn.ReLU(), nn.MaxPool2d(2),
                ])
                channels = next_channels
            self.visual = nn.Sequential(
                *blocks, nn.AdaptiveAvgPool2d((1, 4)), nn.Flatten(),
                nn.Linear(512, 32), nn.ReLU(),
            )
            input_width += 32
        self.head = nn.Sequential(
            nn.Linear(input_width, 64), nn.ReLU(),
            nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 4),
        )
        with torch.no_grad():
            nn.init.normal_(self.head[-1].weight, std=0.01)
            self.head[-1].bias.fill_(0.05)
            self.head[-1].bias[0] = 0.8

    def forward(self, images, context):
        if self.variant == "visual":
            context = torch.cat([self.visual(images), context], dim=1)
        raw = self.head(context)
        stop = raw[:, :1]
        return torch.cat([stop, stop + raw[:, 1:] - self.nonstop_cost_discount], dim=1)


def load_policy(checkpoint_path, device):
    """Load a frozen validation-selected policy, including its calibrated offset."""
    saved = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=True)
    model = CostPolicy(saved["variant"])
    model.load_state_dict(saved["model"])
    return model.to(device).eval()
