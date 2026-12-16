"""Two-stage fixed dual spatial contrast encoder. Inputs are paired feature grids."""
from pathlib import Path
import math

import torch
from torch import nn
from torch.nn import functional as F


def half_contrast(x):
    """Accumulate half the centered responses of overlapping three-cell windows."""
    left, mid, right = x[..., :-2], x[..., 1:-1], x[..., 2:]
    mean = (left + mid + right) / 3.0
    return (
        F.pad((left - mean) * 0.5, (0, 2))
        + F.pad((mid - mean) * 0.5, (1, 1))
        + F.pad((right - mean) * 0.5, (2, 0))
    )


def axis(fused, difference):
    f = half_contrast(fused)
    g = half_contrast(difference)
    return f + g, f - g


def spatial(rgb, lidar):
    """Inputs are scaled subregion logits. Return two contrast streams."""
    fused = (rgb + lidar).sigmoid()
    difference = rgb.sigmoid() - lidar.sigmoid()
    a, b = axis(fused, difference)
    u, v = axis(fused.transpose(-1, -2), difference.transpose(-1, -2))
    return torch.cat((a + u.transpose(-1, -2), b + v.transpose(-1, -2)), dim=1) / 6.0


class FeatureBlock(nn.Module):
    def __init__(self, channels, kernel):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(channels, 64, kernel, padding=kernel // 2),
            nn.GroupNorm(8, 64),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.conv(x)


class ContrastLayer(nn.Module):
    def __init__(self, early):
        super().__init__()
        self.prob = nn.Conv2d(128, 8, 1, groups=2)
        self.value = nn.Conv2d(128, 64, 1, groups=2, bias=False)
        self.mix = nn.Sequential(
            nn.GroupNorm(8, 64, affine=False),
            nn.Conv2d(64, 64, 3 if early else 1, padding=int(early), bias=False),
        )
        self.alpha = nn.Parameter(torch.full((1, 64, 1, 1), 0.5))

    def forward(self, a, b, prior=None):
        coord = self.prob(torch.cat((a, b), dim=1))
        if prior is not None:
            a, b = a + prior, b + prior
        values = self.value(torch.cat((a, b), dim=1)).unflatten(1, (8, 8))
        r, l = values.chunk(2, dim=1)
        task = (r + l) / math.sqrt(2.0)
        # Exclude both partially or fully padded token rows from spatial windows.
        signal = spatial(r[:, :, :, 2:] / math.sqrt(2.0), l[:, :, :, 2:] / math.sqrt(2.0))
        padded = F.pad(signal.flatten(1, 2), (0, 0, 2, 0))
        return self.alpha * self.mix(padded), coord, task


class DSCENet(nn.Module):
    """Return padded B x 96 x 160 logits. Use predict() for cropped probabilities."""
    def __init__(self, *, match_training_rng=False):
        super().__init__()
        self.r = nn.Sequential(FeatureBlock(384, 1), FeatureBlock(64, 3))
        self.l = nn.Sequential(FeatureBlock(16, 3), FeatureBlock(64, 3))
        self.decoder = nn.Sequential(
            nn.Conv2d(64, 64, 1), nn.GELU(), nn.Conv2d(64, 16, 1), nn.PixelShuffle(4)
        )
        if match_training_rng:
            # The original shared constructor initialized and discarded these
            # projections. Advance the CPU generator for the same initial state.
            for cin, cout in ((128, 32), (32, 4), (132, 32), (32, 1)):
                nn.Conv2d(cin, cout, 1)
        self.first = ContrastLayer(early=True)
        self.last = ContrastLayer(early=False)

    def forward(self, rgb, lidar, aux=False):
        if (rgb.shape[1:] != (384, 24, 40) or lidar.shape[1:] != (16, 24, 40)
                or len(rgb) != len(lidar)):
            raise ValueError("Expected paired (B,384,24,40) and (B,16,24,40) tensors")
        a, b = self.r[0](rgb), self.l[0](lidar)
        u, p, s = self.first(a, b)
        x, y = self.r[1](a), self.l[1](b)
        v, q, t = self.last(x, y, u)
        logits = self.decoder(x + y + u + v)[:, 0].float()
        return (logits, p, q, s, t) if aux else logits

    @torch.inference_mode()
    def predict(self, rgb, lidar):
        return self(rgb, lidar)[:, 6:].sigmoid()


def load_model(path, device="cpu"):
    state = torch.load(Path(path), map_location="cpu", weights_only=True)
    model = DSCENet()
    model.load_state_dict(state, strict=True)
    return model.to(device=device, memory_format=torch.channels_last).eval()
