"""Reproduce the adaptive DSCE-Net rows of Tables 1, 2 and S2 from unit counts."""
import csv
import hashlib
from pathlib import Path

import numpy as np

from dsce.metrics import scores


COUNTS = Path(__file__).resolve().parent / "results" / "counts.csv"
SHA256 = "0f3b0ee77addadad319265acf46d8fe824d0a4f67a94b7c03716ada9d5ce5cf5"
SEEDS = (1701, 2718, 3141, 5772, 8119)
# Number of counting units and total frames per seed.
SPLITS = {
    "ORAD-3D": (12, 1663),
    "Finnish Winter test": (2, 800),
    "Finnish Winter validation": (2, 200),
    "A2D2": (21, 1008),
    "KITTI Road": (75, 289),
    "KITTI semantic": (8, 32),
}
TRANSFER = ("A2D2", "KITTI Road", "KITTI semantic")


def _load_counts():
    # Accept either LF or CRLF checkouts and reject a partial or mismatched release.
    data = COUNTS.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("Unexpected results/counts.csv. Restore the file from this release.")
    groups = {(name, seed): [] for name in SPLITS for seed in SEEDS}
    fields = ("tp", "tn", "errors", "i2", "u2")
    for row in csv.DictReader(data.decode("ascii").splitlines()):
        group = groups[row["setting"], int(row["seed"])]
        group.append((int(row["frames"]), tuple(int(row[f]) for f in fields)))
    for (name, seed), group in groups.items():
        if (len(group), sum(n for n, _ in group)) != SPLITS[name]:
            raise ValueError(f"Incomplete counts for {name}, seed {seed}")
    return {key: [values for _, values in group] for key, group in groups.items()}


def report(n_seeds: int = 5) -> dict[str, np.ndarray]:
    """Return [road IoU, mIoU, boundary IoU] in percent for 3 or 5 seeds.

    Three seeds reproduce Table 1. Five reproduce Tables 2 and S2.
    All scores use pooled counts within a day (ORAD-3D) or dataset split.
    """
    if n_seeds not in (3, 5):
        raise ValueError("Select 3 seeds for Table 1 or 5 seeds for Tables 2 and S2.")
    groups = _load_counts()
    seeds = SEEDS[:n_seeds]

    def pooled(name, seed):
        return scores(np.sum(groups[name, seed], axis=0, dtype=np.int64))

    # Each day has equal weight, regardless of how many frames it contains.
    days = [np.mean([scores(row) for row in groups["ORAD-3D", s]], axis=0) for s in seeds]
    # Pool both drives per split, then weight the 800- and 200-frame splits equally.
    winter = [(pooled("Finnish Winter test", s) + pooled("Finnish Winter validation", s)) / 2
              for s in seeds]
    result = {"ORAD-3D": np.mean(days, axis=0), "Finnish Winter": np.mean(winter, axis=0)}
    if n_seeds == 5:
        for name in TRANSFER:
            result[name] = np.mean([pooled(name, s) for s in seeds], axis=0)
    return result


def _print_table(title, rows):
    print(f"\n{title} (%)")
    print(f"{'Evaluation setting':<22} {'Road IoU':>10} {'mIoU':>10} {'B-IoU':>10}")
    for name, (road, miou, boundary) in rows.items():
        print(f"{name:<22} {road:10.3f} {miou:10.3f} {boundary:10.3f}")


if __name__ == "__main__":
    three, five = report(3), report()
    print("DSCE-Net with adaptive paired projection")
    _print_table("Table 1, 3 seeds", three)
    _print_table("Table 2, 5 seeds", {k: five[k] for k in three})
    _print_table("Table S2, 5 seeds", {k: five[k] for k in TRANSFER})
