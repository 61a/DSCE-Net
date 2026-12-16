"""Paired feature caches, label masses and source date splits."""
from pathlib import Path

import numpy as np
import torch


def read_cache(path, require_targets=False):
    with np.load(Path(path), allow_pickle=False) as data:
        def tensor(key, shape):
            x = torch.from_numpy(data[key]).float()
            if len(x.shape) != 4 and key == "r":
                raise ValueError("Expected a batch of camera features")
            if key == "r" and x.shape[1:] == (24, 40, 384):
                x = x.permute(0, 3, 1, 2)
            if x.shape[1:] != shape or not len(x) or not torch.isfinite(x).all():
                raise ValueError(f"Invalid {key}, expected finite (N, {shape})")
            return x

        r = tensor("r", (384, 24, 40))
        l = tensor("l", (16, 24, 40))
        if len(r) != len(l):
            raise ValueError("Unpaired observations")
        targets = None
        if require_targets or "y" in data or "w" in data:
            y = tensor("y", (96, 160))
            w = tensor("w", (96, 160))
            if (len(y) != len(r) or len(w) != len(r) or w[:, :6].any()
                    or (y < 0).any() or (w < y).any() or (w > 1).any() or not w.any()):
                raise ValueError("Expected 0 <= y <= w <= 1 with six invalid top rows")
            targets = y, w
        dates = data["date"] if "date" in data else None
        if dates is not None and (dates.shape != (len(r),) or dates.dtype.kind not in "USi"):
            raise ValueError("date must be an unpickled string or integer vector")
        return r, l, targets, dates


def indices(n, dates, fold, training):
    if fold == 3:
        return np.arange(n)
    if dates is None or len(np.unique(dates)) < 3:
        raise ValueError("Fold evaluation needs at least three acquisition dates")
    held = np.isin(dates, np.unique(dates)[fold::3])
    return np.flatnonzero(~held if training else held)


def features(r, l, device):
    return tuple(x.to(device=device, memory_format=torch.channels_last) for x in (r, l))
