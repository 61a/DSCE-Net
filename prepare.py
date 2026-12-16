"""Make one ORAD-3D feature cache from a CSV of aligned sensor paths."""
import argparse
import csv
from pathlib import Path

import numpy as np

from dsce.sensors import acp_logits, geometry, labels, load_visual, visual


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", type=Path)
    parser.add_argument("--dino-repo", type=Path, required=True)
    parser.add_argument("--dino-weights", type=Path, required=True)
    parser.add_argument("--acp-weights", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    import cv2
    if args.output.exists():
        parser.error("Choose a new output path")
    root = args.index.parent
    with args.index.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        parser.error("Empty CSV")
    rgb_net = load_visual(args.dino_repo, args.dino_weights, args.device)
    geo_net = acp_logits(args.acp_weights)
    keys = ["r", "l", "date"] + (["y", "w"] if "mask" in rows[0] else [])
    arrays = {key: [] for key in keys}
    for row in rows:
        image = cv2.imread(str(root / row["rgb"]), cv2.IMREAD_COLOR)
        if image is None or image.shape != (720, 1280, 3):
            raise ValueError("Expected an ORAD-3D color image of size 1280 x 720")
        points = np.fromfile(root / row["cloud"], dtype="<f4").reshape(-1, 5)
        calib = {}
        for line in (root / row["calib"]).read_text(encoding="utf-8-sig").splitlines():
            if line.strip():
                key, values = line.split(":", 1)
                calib[key] = np.fromstring(values, sep=" ", dtype=np.float32)
        arrays["r"].append(visual(image[:, :, ::-1], rgb_net, args.device))
        arrays["l"].append(geometry(points, calib, geo_net))
        arrays["date"].append(row["date"])
        if "mask" in row:
            mask = cv2.imread(str(root / row["mask"]), cv2.IMREAD_UNCHANGED)
            if mask is None:
                raise FileNotFoundError(row["mask"])
            y, w = labels(mask)
            arrays["y"].append(y)
            arrays["w"].append(w)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as out:
        np.savez(out, **{key: np.stack(values) for key, values in arrays.items()})


if __name__ == "__main__":
    main()
