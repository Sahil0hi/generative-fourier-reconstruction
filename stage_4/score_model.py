"""Noise-conditioned image prior for 28 × 28 OrganAMNIST."""

import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


class ScoreBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, embedding_size: int):
        super().__init__()
        self.conv_in = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.norm_in = nn.GroupNorm(4, out_channels)
        self.condition = nn.Linear(embedding_size, out_channels)
        self.conv_out = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.norm_out = nn.GroupNorm(4, out_channels)
        self.skip = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv2d(in_channels, out_channels, 1)
        )

    def forward(self, image: torch.Tensor, embedding: torch.Tensor) -> torch.Tensor:
        features = self.norm_in(self.conv_in(image))
        features = features + self.condition(embedding)[:, :, None, None]
        features = self.norm_out(self.conv_out(F.silu(features)))
        return F.silu(features + self.skip(image))


class ScoreNetwork(nn.Module):
    """Predict the unit Gaussian corruption in x_sigma = x + sigma * epsilon."""

    def __init__(self, width: int = 32):
        super().__init__()
        if width < 4 or width % 4:
            raise ValueError("The network width must be a positive multiple of four.")

        self.noise_embedding = nn.Sequential(
            nn.Linear(1, width), nn.SiLU(), nn.Linear(width, width)
        )
        self.input = nn.Conv2d(1, width, 3, padding=1)
        self.encode28 = ScoreBlock(width, width, width)
        self.down14 = nn.Conv2d(width, 2 * width, 4, stride=2, padding=1)
        self.encode14 = ScoreBlock(2 * width, 2 * width, width)
        self.down7 = nn.Conv2d(2 * width, 2 * width, 4, stride=2, padding=1)
        self.middle = ScoreBlock(2 * width, 2 * width, width)
        self.decode14 = ScoreBlock(4 * width, 2 * width, width)
        self.decode28 = ScoreBlock(3 * width, width, width)
        self.output = nn.Conv2d(width, 1, 3, padding=1)

    def forward(self, noisy_images: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        embedding = self.noise_embedding(sigma.log().reshape(-1, 1))
        skip28 = self.encode28(self.input(noisy_images - 0.5), embedding)
        skip14 = self.encode14(self.down14(skip28), embedding)
        middle = self.middle(self.down7(skip14), embedding)
        up14 = F.interpolate(middle, size=skip14.shape[-2:], mode="nearest")
        decoded14 = self.decode14(torch.cat((up14, skip14), dim=1), embedding)
        up28 = F.interpolate(decoded14, size=skip28.shape[-2:], mode="nearest")
        decoded28 = self.decode28(torch.cat((up28, skip28), dim=1), embedding)
        return self.output(decoded28)

    def score(self, noisy_images: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        """Return the score in the same image coordinates used for corruption."""
        return -self(noisy_images, sigma) / sigma.reshape(-1, 1, 1, 1)


def load_score_checkpoint(path: str | Path, device: str | torch.device) -> tuple:
    """Load weights and run metadata, with the network frozen for inference."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("format") != "organamnist_score_v1":
        raise ValueError(f"Unrecognized score checkpoint format in {path}.")

    sigmas = checkpoint["sigmas"]
    if (
        len(sigmas) < 2
        or any(not math.isfinite(sigma) or sigma <= 0 for sigma in sigmas)
        or any(a <= b for a, b in zip(sigmas, sigmas[1:]))
    ):
        raise ValueError(f"Expected strictly decreasing positive noise levels in {path}.")

    model = ScoreNetwork(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state"])
    model.to(device).eval().requires_grad_(False)
    return model, checkpoint
