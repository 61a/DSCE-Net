# DSCE-Net

**Dual Spatial Contrast Encoding for Camera–LiDAR Off-Road Segmentation**

[中文说明](README.zh-CN.md) · [Network](dsce/model.py) · [Checkpoints](checkpoints) · [Reproduction](REPRODUCING.md) · [Attribution and use](NOTICE.md)

A road shoulder can be visible in LiDAR even when it is hard to distinguish in the image. If local changes in appearance and height point in opposite directions, their fused response can become nearly constant. DSCE-Net keeps both the spatial change in the fused response and the spatial change in the difference between the two sensor responses.

This repository contains the fixed two-stage DSCE-Net, its training objective, inference and evaluation scripts, an ORAD-3D sensor adapter, and **12 trained PyTorch checkpoints**. The segmentation network has **163,808 trainable parameters**. That count excludes the two frozen feature extractors.

## Start with a trained checkpoint

Use Python 3.10 or later in a fresh environment. Install a PyTorch build appropriate for your hardware. The commands below work with CPU inference and synthetic inputs, without downloading any dataset or sensor backbone.

```bash
git clone https://github.com/61a/DSCE-Net.git
cd DSCE-Net
python -m pip install -r requirements.txt
python verify.py
python infer.py --demo
python report.py
python -m unittest discover -s tests -v
```

The demo produces two 90 × 160 prediction grids on random features. This tests the forward pass. The table printed by `report.py` comes from archived evaluation counts. Neither command evaluates the synthetic inputs as a benchmark.

### Choose a checkpoint

| Use | Checkpoints | Training subset |
|---|---|---|
| Inference on a new scene | [Default](checkpoints/full/seed-1701.pt) · [2718](checkpoints/full/seed-2718.pt) · [3141](checkpoints/full/seed-3141.pt) | All 1,663 source frames |
| Held-out dates in fold 0 | [Three replicates](checkpoints/fold-0) | 1,075 frames |
| Held-out dates in fold 1 | [Three replicates](checkpoints/fold-1) | 1,131 frames |
| Held-out dates in fold 2 | [Three replicates](checkpoints/fold-2) | 1,120 frames |

Each `.pt` file is a tensor state dictionary. The files are stored directly in Git. [The manifest](checkpoints/manifest.json) lists SHA-256 digests, initialization seeds and sample-order checksums. The default is one full-source replicate. Reported scores average independent runs.

### Run on paired observations

```bash
python infer.py --input data/scene.npz --output outputs/scene.npz
```

The input archive holds aligned camera features `r` of shape `[N,384,24,40]` and LiDAR features `l` of shape `[N,16,24,40]`. Predictions contain `probability`, `mask` and source row `index`. See [input preparation](REPRODUCING.md#prepare-orad-3d) to start with images, point clouds and calibration. Raw observations require separately obtained DINOv3 and AME-2 models.

```python
import torch
from dsce import load_model

model = load_model("checkpoints/full/seed-1701.pt")
rgb = torch.zeros(1, 384, 24, 40)
lidar = torch.zeros(1, 16, 24, 40)
probability = model.predict(rgb, lidar)
assert probability.shape == (1, 90, 160)
```

## How the encoder works

Each sensor projects its features into corresponding road subregions. For the scaled branch logits $r$ and $l$, define $p=\\sigma(r+l)$ and $d=\\sigma(r)-\\sigma(l)$. Let $C$ center every overlapping horizontal and vertical three-cell window, accumulate each contribution at its original position and divide by six. The two spatial codes are

$$
z_R=\\tfrac12[C(p)+C(d)],\\qquad z_L=\\tfrac12[C(p)-C(d)].
$$

Their sum recovers the fused contrast. Their difference retains the signed change in the relative sensor responses. The first layer mixes neighboring codes with a 3 × 3 convolution. The second uses the first layer's output in both branches and mixes channels with a 1 × 1 convolution. A subpixel decoder predicts road logits. The paired responses are learned features, without a guarantee that a particular response identifies a causal sensor contribution.

## Reference results

All values are percentages. The [protocol](REPRODUCING.md#evaluation) specifies the foreground classes and aggregation for each setting.

| Setting | Frames | Road or proxy IoU | mIoU | Boundary IoU |
|---|---:|---:|---:|---:|
| ORAD-3D, cross-date | 1,663 | 88.530 | 91.555 | 28.300 |
| Finnish Winter, test routes | 800 | 88.208 | 90.562 | 27.895 |
| Finnish Winter, validation routes | 200 | 86.820 | 89.454 | 26.969 |
| KITTI, eight-trajectory subset | 32 | 86.123 | 90.890 | 30.624 |
| GOOSE, proxy foreground | 955 | 80.277 | 87.678 | 24.070 |
| RELLIS-3D, proxy foreground | 1,672 | 32.187 | 50.123 | 8.609 |

KITTI results cover a research subset of labeled training imagery. The winter, GOOSE and RELLIS-3D settings were examined during development and support retrospective analysis. Different foreground definitions limit comparisons across rows.

For attribution, name **DSCE-Net**, link this repository and record the commit SHA and checkpoint filename. See [NOTICE.md](NOTICE.md) for external dependencies and scope.
