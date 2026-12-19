"""Make one ORAD-3D feature cache from a CSV of aligned sensor paths."""
import argparse
import csv
from pathlib import Path

import numpy as np

from dsce.sensors import acp_logits, geometry, labels, load_visual, visual_batch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", type=Path)
    parser.add_argument("--dino-repo", type=Path, required=True)
    parser.add_argument("--dino-weights", type=Path, required=True)
    parser.add_argument("--acp-weights", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch", type=int, default=12, help="Images per DINOv3 batch")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.batch < 1:
        parser.error("Batch size must be positive")
    if args.output.exists():
        parser.error("Choose a new output path")
    root = args.index.parent
    with args.index.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        parser.error("Empty CSV")
    import cv2

    rgb_net = load_visual(args.dino_repo, args.dino_weights, args.device)
    geo_net = acp_logits(args.acp_weights)
    n = len(rows)
    arrays = {
        "r": np.empty((n, 384, 24, 40), dtype=np.float16),
        "l": np.empty((n, 16, 24, 40), dtype=np.float32),
        "date": np.asarray([row["date"] for row in rows]),
    }
    if "mask" in rows[0]:
        for key in ("y", "w"):
            arrays[key] = np.empty((n, 96, 160), dtype=np.float32)

    for start in range(0, n, args.batch):
        stop = min(start + args.batch, n)
        images = []
        for i in range(start, stop):
            row = rows[i]
            image = cv2.imread(str(root / row["rgb"]), cv2.IMREAD_COLOR)
            if image is None or image.shape != (720, 1280, 3):
                raise ValueError("Expected an ORAD-3D color image of size 1280 x 720")
            points = np.fromfile(root / row["cloud"], dtype="<f4").reshape(-1, 5)
            calib = {}
            for line in (root / row["calib"]).read_text(encoding="utf-8-sig").splitlines():
                if line.strip():
                    key, values = line.split(":", 1)
                    calib[key] = np.fromstring(values, sep=" ", dtype=np.float32)
            images.append(image)
            arrays["l"][i] = geometry(points, calib, geo_net)
            if "mask" in row:
                mask = cv2.imread(str(root / row["mask"]), cv2.IMREAD_UNCHANGED)
                if mask is None:
                    raise FileNotFoundError(row["mask"])
                arrays["y"][i], arrays["w"][i] = labels(mask)
        arrays["r"][start:stop] = visual_batch(images, rgb_net, args.device, bgr=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as out:
        np.savez(out, **arrays)


if __name__ == "__main__":
    main()
