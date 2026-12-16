"""Reconstruct the six reported settings from anonymous unit counts."""
from collections import defaultdict
import csv
from pathlib import Path

import numpy as np

from dsce.metrics import scores


def report():
    rows = defaultdict(lambda: defaultdict(list))
    keys = ("tp", "tn", "errors", "i2", "u2")
    with Path(__file__).with_name("results").joinpath("counts.csv").open() as src:
        for row in csv.DictReader(src):
            rows[row["setting"]][row["seed"]].append([int(row[k]) for k in keys])
    result = {}
    for setting, seeds in rows.items():
        estimates = []
        for units in seeds.values():
            if setting == "ORAD-3D":
                estimates.append(np.mean([scores(row) for row in units], axis=0))
            else:
                estimates.append(scores(np.sum(units, axis=0, dtype=np.int64)))
        result[setting] = np.mean(estimates, axis=0)
    return result


if __name__ == "__main__":
    print(f"{'Setting':28} {'Road IoU':>10} {'mIoU':>10} {'B-IoU':>10}   (%)")
    for name, (road, miou, boundary) in report().items():
        print(f"{name:28} {road:10.3f} {miou:10.3f} {boundary:10.3f}")
