"""Check the paper checkpoint grid, sampling schedules and a synthetic forward pass."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from dsce import DSCENet, load_model
from dsce.training import schedule, stages_for

ROOT = Path(__file__).resolve().parent


def require(condition, context):
    if not condition:
        raise ValueError(context)


def verify(initial=False):
    torch.set_num_threads(1)
    manifest = json.loads((ROOT / "checkpoints/manifest.json").read_text())
    expected = {f"checkpoints/{split}/seed-{seed}.pt"
                for split in ("full", "fold-0", "fold-1", "fold-2")
                for seed in (1701, 2718, 3141, 5772, 8119)}
    files = {p.relative_to(ROOT).as_posix() for p in (ROOT / "checkpoints").rglob("*.pt")}
    require(set(manifest) == files == expected, "Incomplete or unexpected checkpoint set")
    require(len({m["sha256"] for m in manifest.values()}) == len(expected), "Duplicate weights")
    torch.manual_seed(17)
    rgb = torch.randn(1, 384, 24, 40)
    lidar = torch.randn(1, 16, 24, 40)
    for name, item in manifest.items():
        path = ROOT / name
        require(hashlib.sha256(path.read_bytes()).hexdigest() == item["sha256"], name)
        net = load_model(path)
        require(sum(p.numel() for p in net.parameters()) == 163888, name)
        require(all(torch.isfinite(p).all() for p in net.parameters()), name)
        out = net.predict(rgb, lidar)
        require(out.shape == (1, 90, 160) and torch.isfinite(out).all(), name)
        k, seed = item["fold"], item["training_seed"]
        require(path.parent.name == ("full" if k == 3 else f"fold-{k}"), name)
        require(path.stem == f"seed-{item['seed']}", name)
        require(seed == 1000 * item["seed"] + 1200 + 3 * k, name)
        n = item["train_frames"]
        require(n == (1075, 1131, 1120, 1663)[k], name)
        stages = stages_for(n)
        require(sum(v[0] for v in stages) == item["updates"], name)
        for j, (steps, batch, _) in enumerate(stages):
            plan = schedule(seed + j, steps, batch, n)
            require(hashlib.sha256(plan.tobytes()).hexdigest() == item["order_sha256"][j], name)
        if initial:
            torch.manual_seed(seed)
            init = DSCENet(match_training_rng=True)
            raw = b"".join(t.numpy().tobytes() for k, t in init.state_dict().items()
                           if not k.endswith(".theta"))
            require(hashlib.sha256(raw).hexdigest() == item["common_initial_sha256"],
                    f"{name}: initialization differs. Use Linux PyTorch 2.4.0 for --initial.")
        print("OK", name)
    print(f"Verified {len(manifest)} adaptive segmentation heads.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initial", action="store_true", help="Check exact initialization in the reference Linux PyTorch 2.4.0 runtime")
    verify(parser.parse_args().initial)
