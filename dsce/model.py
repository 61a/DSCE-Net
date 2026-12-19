"""Two-stage adaptive dual spatial contrast encoder. Inputs are paired feature grids."""
from pathlib import Path
import math

import torch
from torch import nn
from torch.nn import functional as F


def axis_contrast(x):
    """Accumulate the centered responses of overlapping three-cell windows."""
    left, mid, right = x[..., :-2], x[..., 1:-1], x[..., 2:]
    mean = (left + mid + right) / 3.0
    return (
        F.pad(left - mean, (0, 2))
        + F.pad(mid - mean, (1, 1))
        + F.pad(right - mean, (2, 0))
    )


def contrast(x):
    """Apply the same six-window stencil to every channel, including at borders."""
    return (axis_contrast(x) + axis_contrast(x.mT).mT) / 6.0


def spatial(rgb, lidar):
    """Compute F and G on the common grid of paired, scaled subregion logits."""
    fused = (rgb + lidar).sigmoid()
    difference = rgb.sigmoid() - lidar.sigmoid()
    return torch.cat((contrast(fused), contrast(difference)), dim=1)


class AdaptiveProjection(nn.Module):
    """Sum-constrained projection followed by independent quadrant normalization."""
    def __init__(self):
        super().__init__()
        # One five-coefficient vector per subregion type, shared across quadrants.
        self.theta = nn.Parameter(torch.zeros(5, 8))

    def retention(self, f, g):
        a, b = f.abs(), g.abs()
        weights = self.theta[:, None, :].expand(5, 4, 8).reshape(5, 1, 32, 1, 1)
        bias, wf, wg, wd, wc = weights.unbind()
        z = (math.log(9.0) + bias
             + wf * torch.log1p(32 * a) + wg * torch.log1p(32 * b)
             + wd * (b - a) / (a + b + 1e-3)
             + wc * (2 * f * g) / (f.square() + g.square() + 1e-5))
        return z.sigmoid()

    def project(self, x):
        f, g = x.chunk(2, dim=1)
        h = self.retention(f, g) * g
        return torch.cat((f + h, f - h), dim=1) * 0.5

    def forward(self, x):
        # Each component gets four groups of eight channels, one per quadrant.
        return F.group_norm(self.project(x), 8, eps=1e-5)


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
            AdaptiveProjection(),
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
        return road_probability(self(rgb, lidar)[:, 6:])


def road_probability(logits):
    """Keep thresholding at 0.5 consistent with the sign of the raw logit."""
    prob = logits.sigmoid()
    half = prob.new_tensor(0.5)
    return torch.where((logits < 0) & (prob >= half),
                       torch.nextafter(half, prob.new_zeros(())), prob)


def load_model(path, device="cpu"):
    state = torch.load(Path(path), map_location="cpu", weights_only=True)
    model = DSCENet()
    model.load_state_dict(state, strict=True)
    return model.to(device=device, memory_format=torch.channels_last).eval()
