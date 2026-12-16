"""Check all 12 checkpoint digests, loads, training orders and synthetic predictions."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from dsce import DSCENet, load_model
from dsce.training import schedule, STAGES

ROOT = Path(__file__).resolve().parent


def verify(initial=False):
    torch.set_num_threads(1)
    manifest = json.loads((ROOT / "checkpoints/manifest.json").read_text())
    expected = {f"checkpoints/{split}/seed-{seed}.pt"
                for split in ("full", "fold-0", "fold-1", "fold-2")
                for seed in (1701, 2718, 3141)}
    assert set(manifest) == expected
    torch.manual_seed(17)
    rgb = torch.randn(1, 384, 24, 40)
    lidar = torch.randn(1, 16, 24, 40)
    for name, item in manifest.items():
        path = ROOT / name
        assert hashlib.sha256(path.read_bytes()).hexdigest() == item["sha256"], name
        net = load_model(path)
        assert sum(p.numel() for p in net.parameters()) == 163808
        assert all(torch.isfinite(p).all() for p in net.parameters())
        out = net.predict(rgb, lidar)
        assert out.shape == (1, 90, 160) and torch.isfinite(out).all()
        seed = item["training_seed"]
        for j, (steps, batch, _) in enumerate(STAGES):
            plan = schedule(seed + j, steps, batch, item["train_frames"])
            assert hashlib.sha256(plan.tobytes()).hexdigest() == item["order_sha256"][j], name
        if initial:
            torch.manual_seed(seed)
            init = DSCENet(match_training_rng=True)
            raw = b"".join(t.numpy().tobytes() for t in init.state_dict().values())
            assert hashlib.sha256(raw).hexdigest() == item["initial_sha256"], name
        print("OK", name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initial", action="store_true", help="Requires matching initialization runtime")
    verify(parser.parse_args().initial)
