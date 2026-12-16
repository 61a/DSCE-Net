"""Mass-weighted binary IoU and a two-cell inner boundary IoU."""
import numpy as np
import torch
from torch.nn import functional as F


def counts(pred, y, w):
    if pred.shape != y.shape or w.shape != y.shape or pred.ndim != 3:
        raise ValueError("Expected matching B x H x W arrays")
    pred = pred.bool()
    bg_mass = w - y
    fg, bg = y > bg_mass, y < bg_mass
    valid = fg | bg

    def near(x):
        return F.max_pool2d(x[:, None].float(), 5, stride=1, padding=2)[:, 0].bool()

    truth = fg & near(bg)
    edge = pred & valid & near(~pred & valid)
    tp = y[pred].double().sum()
    tn = bg_mass[~pred].double().sum()
    err = torch.where(pred, bg_mass, y).double().sum()
    return tuple(float(x) for x in (tp, tn, err, (edge & truth).sum(), (edge | truth).sum()))


def scores(row):
    tp, tn, err, i, u = row
    road = tp / (tp + err) if tp + err else float("nan")
    bg = tn / (tn + err) if tn + err else float("nan")
    boundary = i / u if u else float("nan")
    return np.array([road, (road + bg) * 0.5, boundary]) * 100


def evaluate(mask, y, w, groups=None):
    if groups is None:
        values = scores(counts(mask, y, w))
    else:
        values = np.mean([scores(counts(mask[groups == g], y[groups == g], w[groups == g]))
                          for g in np.unique(groups)], axis=0)
    return dict(zip(("road_iou_pct", "miou_pct", "boundary_iou_pct"), values.tolist()))
