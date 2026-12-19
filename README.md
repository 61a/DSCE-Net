# DSCE-Net: Dual Spatial Contrast Encoding for Camera–LiDAR Off-Road Segmentation

[中文说明](README.zh-CN.md) · [Model](dsce/model.py) · [Checkpoints](checkpoints/manifest.json) · [Reproduction](REPRODUCING.md) · [Attribution](NOTICE.md)

When the camera and LiDAR responses change in opposite directions at a road shoulder, the fused response can be nearly as uniform as it is inside the road. **DSCE-Net** measures how both the fused response and the signed difference between streams vary across the same neighborhood. It uses these two contrasts to distinguish regions with similar fused contrast but different spatial patterns in each sensor.

This repository provides the **adaptive two-stage network**, training and inference code, an ORAD-3D feature adapter, **20 trained segmentation heads** and the aggregate counts behind the DSCE-Net rows of Tables 1, 2 and S2.

## Quick start

Use Python 3.10 and a PyTorch build appropriate for your hardware. The demo and tests run on CPU without downloading sensor backbones or datasets.

```bash
git clone https://github.com/61a/DSCE-Net.git
cd DSCE-Net
python -m pip install -r requirements.txt
python verify.py
python infer.py --demo
python report.py
python -m unittest discover -s tests -v
```

- `verify.py` checks file digests, strict model loading, training orders and a synthetic forward pass for all 20 heads.
- `infer.py --demo` runs the default full-source checkpoint on two synthetic feature pairs and returns a grid of size 90 × 160 per frame.
- `report.py` recomputes the paper metrics from [archived counts](results/counts.csv). It does not run inference on the datasets.

## Use the trained weights

| Purpose | Weights | Training frames | Updates |
|---|---|---:|---:|
| Transfer or a new scene | [Full source](checkpoints/full) | 1,663 | 3,119 |
| ORAD-3D held-out dates, fold 0 | [Fold 0](checkpoints/fold-0) | 1,075 | 2,016 |
| ORAD-3D held-out dates, fold 1 | [Fold 1](checkpoints/fold-1) | 1,131 | 2,121 |
| ORAD-3D held-out dates, fold 2 | [Fold 2](checkpoints/fold-2) | 1,120 | 2,100 |

Each directory has one PyTorch state dictionary per seed. For a new scene, start with [1701](checkpoints/full/seed-1701.pt). The other full-source runs are [2718](checkpoints/full/seed-2718.pt), [3141](checkpoints/full/seed-3141.pt), [5772](checkpoints/full/seed-5772.pt) and [8119](checkpoints/full/seed-8119.pt). Reported means average **scores** across runs. No ensemble is required.

The head takes aligned DINOv3 ViT-S/16 features `r` of shape `[N,384,24,40]` and LiDAR features `l` of shape `[N,16,24,40]`. The two frozen feature extractors are external dependencies. See [Prepare ORAD-3D](REPRODUCING.md#prepare-orad-3d) for their sources and hashes.

```bash
python infer.py --input data/scene.npz --output outputs/scene.npz
```

The output contains `probability`, a Boolean road `mask` and the input row `index`. For a labeled ORAD-3D cache, use the matching held-out fold rather than evaluating the full-source weights on their training data.

```python
import numpy as np
import torch
from dsce import load_model

model = load_model("checkpoints/full/seed-1701.pt")
with np.load("data/scene.npz", allow_pickle=False) as data:
    rgb = torch.from_numpy(data["r"][:1]).float()
    lidar = torch.from_numpy(data["l"][:1]).float()
probability = model.predict(rgb, lidar)  # [1, 90, 160]
```

## Adaptive paired projection

For paired subregion logits $r$ and $\ell$, the same window operator $\mathcal C$ measures spatial variation in the fused road response and in the signed discrepancy between streams:

$$
F=\mathcal C\,\sigma(r+\ell),\qquad G=\mathcal C\,[\sigma(r)-\sigma(\ell)].
$$

The encoder learns a retention coefficient $\rho$ from the magnitudes, relative strength and signed agreement of these contrasts. The pair entering group normalization is

$$
A_R=\tfrac12(F+\rho G),\qquad A_L=\tfrac12(F-\rho G).
$$

The sum preserves $F$ and the difference retains $\rho G$. Projecting before normalization makes the relative normalization scales sensitive to the spatial alignment of $F$ and $\rho G$. Each stage learns five coefficients for each of eight subregion types, shared across quadrants. The two stages add 80 trainable parameters to the fixed projection.

The segmentation head has **163,888 trainable parameters**. With the frozen image and elevation encoders, the full network has **21,800,435 parameters** and uses **59.058 GFLOPs** per frame under the counting convention in Supplement B.2.

## Results reported in the paper

All metrics are percentages. Table 1 uses seeds 1701, 2718 and 3141. Tables 2 and S2 also include 5772 and 8119. Each row uses the final checkpoint after the two training phases.

| Table | Evaluation setting | Seeds | Road IoU | mIoU | Boundary IoU |
|---|---|---:|---:|---:|---:|
| 1 | ORAD-3D cross-day | 3 | 88.276 | 91.319 | 28.895 |
| 1 | Finnish Winter | 3 | 84.291 | 87.186 | 25.734 |
| 2 | ORAD-3D cross-day | 5 | 88.363 | 91.386 | 29.157 |
| 2 | Finnish Winter | 5 | 83.245 | 86.214 | 24.932 |
| S2 | A2D2 | 5 | 86.314 | 89.238 | 32.930 |
| S2 | KITTI Road | 5 | 70.025 | 80.373 | 18.878 |
| S2 | KITTI semantic subset | 5 | 84.749 | 89.938 | 32.935 |

ORAD-3D scores weight the 12 held-out dates equally. Finnish Winter scores weight the test and validation splits equally after pooling counts within each split. The other transfer rows pool counts across frames per seed. KITTI Road uses the labeled training images. See [evaluation details](REPRODUCING.md#evaluation) for foreground definitions and the scope of the transfer comparisons.
