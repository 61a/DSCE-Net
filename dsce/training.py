"""DSCE losses, sampling and two-stage training on cached observations."""
import hashlib
import math

import numpy as np
import torch
from torch.nn import functional as F

from .data import features
from .model import DSCENet


def stages_for(n):
    """Batch-aligned update budgets for the two training phases."""
    if n < 1:
        raise ValueError("Empty source split")
    return ((n, 16, 0.002), (math.ceil(14 * n / 16), 16, 0.0008))


def schedule(seed, steps, batch, n):
    rng = np.random.default_rng(seed)
    size = steps * batch
    order = np.concatenate([rng.permutation(n) for _ in range(math.ceil(size / n))])
    return order[:size].reshape(steps, batch).astype(np.int64, copy=False)


def subregions(a):
    # Within each of four quadrants, supervise four cells, two rows and two columns.
    n, h, w = a.shape
    z = a.reshape(n, h // 4, 2, 2, w // 4, 2, 2)
    z = z.permute(0, 2, 5, 3, 6, 1, 4).flatten(1, 2)
    return torch.cat((z.flatten(2, 3), z.sum(3), z.sum(2)), dim=2)


def objective(model, rgb, lidar, y, w):
    logits, first, last, s, t = model(rgb, lidar, aux=True)
    p = logits.sigmoid()
    ce = (F.softplus(logits) * w - logits * y).sum() / w.sum().clamp_min(1)
    dice = 1 - (2 * (p * y).sum() + 1) / ((p * w + y).sum() + 1)
    total = ce + 0.5 * dice

    sy = F.pixel_unshuffle(F.avg_pool2d(y[:, None], 2), 2)
    sw = F.pixel_unshuffle(F.avg_pool2d(w[:, None], 2), 2)
    h = torch.cat([first, last], 1).unflatten(1, (4, 4))
    quadrants = (F.softplus(h) * sw[:, None] - h * sy[:, None]).sum()
    total = total + 0.25 * (quadrants / (4.0 * sw.sum().clamp_min(1.0)))

    ty, tw = subregions(y), subregions(w)
    regions = (F.softplus(s) + F.softplus(t)) * tw - (s + t) * ty
    return total + 0.25 * (regions.sum() / (2.0 * tw.sum().clamp_min(1.0)))


def fit(r, l, y, w, ids, seed, device):
    torch.manual_seed(seed)
    model = DSCENet(match_training_rng=True).to(device=device, memory_format=torch.channels_last)
    model.train()
    for stage, (steps, batch, lr) in enumerate(stages_for(len(ids))):
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, foreach=True)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=lr * 0.1)
        plan = schedule(seed + stage, steps, batch, len(ids))
        print("Stage", stage + 1, "order SHA-256", hashlib.sha256(plan.tobytes()).hexdigest())
        for step, ix in enumerate(plan):
            take = ids[ix]
            rgb, lidar = features(r[take], l[take], device)
            optimizer.zero_grad(set_to_none=True)
            loss = objective(model, rgb, lidar, y[take].to(device), w[take].to(device))
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite loss")
            loss.backward()
            optimizer.step()
            scheduler.step()
            if step in (0, steps - 1):
                print(f"  step {step + 1}/{steps}  loss {loss.item():.6f}")
    return model
