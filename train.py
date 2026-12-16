"""Train the segmentation network on a labeled source cache."""
import argparse
import os
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch

from dsce.data import indices, read_cache
from dsce.training import fit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=1701, help="Nominal replicate ID")
    parser.add_argument("--fold", type=int, choices=range(4), default=3, help="3 uses all source data")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output path")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    r, l, targets, dates = read_cache(args.cache, require_targets=True)
    ids = indices(len(r), dates, args.fold, training=True)
    seed = 1000 * args.seed + 1200 + 3 * args.fold
    print("Training seed", seed, "frames", len(ids))
    net = fit(r, l, *targets, ids, seed, args.device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as out:
        torch.save(net.cpu().state_dict(), out)


if __name__ == "__main__":
    main()
