"""Predict road probabilities from paired camera and LiDAR feature grids."""
import argparse
from pathlib import Path

import numpy as np
import torch

from dsce import load_model
from dsce.model import road_probability
from dsce.data import features, indices, read_cache
from dsce.metrics import evaluate

CHECKPOINTS = Path(__file__).resolve().parent / "checkpoints"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo", action="store_true", help="Synthetic inputs for a smoke test")
    source.add_argument("--input", type=Path)
    parser.add_argument("--checkpoint", type=Path, help="Default: seed 1701 for the selected split")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--fold", choices=range(4), type=int, default=3)
    args = parser.parse_args()
    if args.batch <= 0:
        parser.error("Batch size must be positive")
    split = "full" if args.fold == 3 else f"fold-{args.fold}"
    checkpoint = args.checkpoint or CHECKPOINTS / split / "seed-1701.pt"
    if checkpoint.resolve().parent.parent == CHECKPOINTS and checkpoint.parent.name != split:
        parser.error("The supplied checkpoint belongs to a different --fold")
    if args.demo and args.fold != 3:
        parser.error("The synthetic demo has no acquisition dates. Use --input for folds.")
    if args.demo:
        torch.manual_seed(7)
        r, l = torch.randn(2, 384, 24, 40), torch.randn(2, 16, 24, 40)
        targets = dates = None
    else:
        r, l, targets, dates = read_cache(args.input)
    ids = indices(len(r), dates, args.fold, training=False)
    model = load_model(checkpoint, args.device)
    scores = []
    with torch.inference_mode():
        for start in range(0, len(ids), args.batch):
            ix = ids[start:start + args.batch]
            logits = model(*features(r[ix], l[ix], args.device))[:, 6:].cpu()
            scores.append(logits)
    logits = torch.cat(scores)
    if not torch.isfinite(logits).all():
        raise ValueError("Invalid prediction")
    mask = logits >= 0
    print("Road probability shape", tuple(logits.shape), "road cells", int(mask.sum()))
    if targets is not None:
        y, w = targets
        groups = dates[ids] if args.fold != 3 else None
        print(evaluate(mask, y[ids, 6:], w[ids, 6:], groups))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("xb") as out:
            np.savez_compressed(out, probability=road_probability(logits).numpy(), mask=mask.numpy(), index=ids)


if __name__ == "__main__":
    main()
