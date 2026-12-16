# Reproducing DSCE-Net

[Quick start](README.md) · [Model](dsce/model.py) · [Training](dsce/training.py) · [Metrics](dsce/metrics.py)

## What can be verified without datasets

Run `python verify.py` to verify the SHA-256 of every archived tensor dictionary, strict loading, finite parameters, output dimensions and the two training permutations. Run `python report.py` to recompute the benchmark table from the included unit counts. These checks do not retrain the model or recreate frame-level predictions.

The reference training environment used Python 3.10, PyTorch 2.4.0, NumPy 1.26.4, CUDA 11.8 and an NVIDIA A100. The portable implementation uses eager execution in place of the original CUDA graph replay. The training constructor preserves the random draws of the original shared stem. Use `python verify.py --initial` in the matching Linux environment to compare the original CPU initialization hashes. Bitwise initializer values can differ across PyTorch versions and platforms even when a trained checkpoint produces the same decisions.

## Prepare ORAD-3D

Cached inputs need only PyTorch and NumPy. For raw observations, install OpenCV with `python -m pip install opencv-python`, install the dependencies of a trusted local DINOv3 checkout and obtain the two external checkpoints listed below. See [NOTICE.md](NOTICE.md) for the sources.

| Frozen checkpoint | SHA-256 |
|---|---|
| `dinov3_vits16_pretrain_lvd1689m-08c60483.pth` | `08c60483bc63c04f533611e34bf70b120eedb7240f469bc16e9e20bf344b941d` |
| `g1LivoxMapping_perframe.pt` | `04a4e8ed88b8aa669e2c48e774267fe5535ac9f94aa83003de64c2cecffdcc98` |

Create a CSV with one aligned frame per row. Paths are relative to the CSV directory. The row below illustrates the format. Remove the entire mask column for unlabeled inference.

```csv
date,rgb,cloud,calib,mask
2021-04-30,images/001.png,clouds/001.bin,calibration/001.txt,masks/001.png
```

```bash
python prepare.py data/source.csv --dino-repo external/dinov3 --dino-weights external/dinov3_vits16_pretrain_lvd1689m-08c60483.pth --acp-weights external/g1LivoxMapping_perframe.pt --device cuda --output data/source.npz
```

The CSV is user-supplied. Keep the source row order fixed for training. The adapter expects an ORAD-3D 1280 × 720 RGB image, little-endian float32 point records with five fields (XYZ, intensity and a fifth unused value), and calibration keys `lidar_R`, `lidar_T`, `cam_RT`, `cam_K`. Each calibration line contains a key, a colon and space-separated values. The ORAD-3D one-based camera projection and vehicle coordinates are specific to this dataset. Other sensors need their own calibration adapters.

The visual adapter resizes to 640 × 360, replicates 24 rows at the top and reads the normalized patch grid at block index 11. The geometry adapter keeps the nearest return per projected pixel. Its first 12 channels contain occupancy, log density, four depth statistics, three height statistics, transformed intensity and two grid coordinates. Its final four channels contain the projected lower height quartile and the keep, trim and drop probabilities of a frozen AME-2 scan encoder.

### Cache format

| NPZ key | Shape | Meaning |
|---|---|---|
| `r` | N × 384 × 24 × 40 | DINOv3 patch features. N × 24 × 40 × 384 is also accepted. |
| `l` | N × 16 × 24 × 40 | Camera-aligned geometric features |
| `date` | N | ISO dates or sortable integer group IDs, required for folds |
| `y` | N × 96 × 160 | Road count divided by the area of an output cell |
| `w` | N × 96 × 160 | Valid count divided by the same area |

For ORAD-3D, a cell covers 8 × 8 native pixels. Road is 255, background is 0 and 128 is ignored. Both masses have six zero rows of top padding. Use numeric arrays with finite values and non-object strings for dates. Inference requires only `r` and `l`. If supplying labels, provide both masses with $0 \\leq y \\leq w \\leq 1$. The loader holds the cache in host memory. For large inference sets, process smaller archives separately.

## Training and inference

```bash
python train.py data/source.npz --seed 1701 --fold 3 --device cuda --output runs/full-1701.pt
python train.py data/source.npz --seed 1701 --fold 0 --device cuda --output runs/fold0-1701.pt
python infer.py --input data/source.npz --fold 0 --checkpoint checkpoints/fold-0/seed-1701.pt --output outputs/fold0.npz
python infer.py --input data/scene.npz --device cuda --checkpoint checkpoints/full/seed-1701.pt --output outputs/scene.npz
```

- Replicate IDs are 1701, 2718 and 3141. The effective seed is `1000 * replicate + 1200 + 3 * fold`. Fold 3 trains on all 1,663 source frames. Folds 0 through 2 hold out every third sorted date starting at the fold index.
- Each stage starts a new AdamW optimizer with weight decay 0.01, batch size 16 and cosine decay to one tenth of the initial learning rate. Stage one runs 96 updates at an initial 0.002. Stage two runs 80 updates at an initial 0.0008. The stage index starting at zero is added to the effective seed for the NumPy permutation generator.
- The loss combines mass-weighted binary cross entropy, soft Dice with coefficient 0.5, and quadrant and subregion objectives with coefficients 0.25 each. Both frozen encoders stay outside the optimization loop.
- The decoder emits 96 × 160 padded logits. Cropping the first six rows gives a 90 × 160 grid. A nonnegative logit is road. When using `--fold`, supply the entire source cache, including all dates, and select the checkpoint for that fold. Without `--fold`, inference uses every input row.

| Held-out fold | Acquisition dates in 2021 |
|---|---|
| 0 | Apr 30, May 07, Jun 08, Jun 12 |
| 1 | May 02, May 08, Jun 09, Jun 15 |
| 2 | May 06, May 09, Jun 11, Jun 19 |

## Evaluation

Road IoU equals TP divided by TP plus all errors. Background IoU replaces TP with TN. The binary mIoU averages both values. These counts use native pixel mass. Boundary IoU uses grid cells. Remove invalid and tied cells, then mark foreground cells within Chebyshev distance two of valid background. Compute the intersection and union of those inner bands for the prediction and reference. An empty denominator produces NaN.

The [unit counts](results/counts.csv) include a setting, replicate, split, anonymous unit number, frame count, foreground and background correct counts (`tp`, `tn`), error count and boundary intersection and union (`i2`, `u2`). ORAD-3D averages the twelve date scores equally within each replicate. For each transfer setting, pool all unit counts within each replicate before scoring. Finally average the three replicate scores. `report.py` uses 64-bit integer sums.

| Setting | Foreground | Other labels |
|---|---|---|
| Finnish Winter | Nonzero road mask | Zero is background |
| KITTI semantic subset | ID 7 | Other 18 evaluated classes are background. Ignore remaining IDs. |
| GOOSE | IDs 3, 9, 11, 23, 24 | Ignore 0, 2, 8, 31, 56 and out-of-table IDs. Remaining classes are background. |
| RELLIS-3D | IDs 1, 3, 10, 23, 33 | Ignore 0, 29, 30 and undefined IDs. Remaining classes are background. |

The two Finnish Winter groups each contain a rural and a suburban sequence. KITTI uses 32 images from eight trajectories in the semantic training set. The two proxy settings include selected non-road surfaces. The released statistics support aggregate recomputation. Exact frame-level transfer replay also requires the original collections, frame selections and dataset-specific alignment.

## Verification scope

All 12 released checkpoints produced identical logits to the archived reference code on a two-frame feature sample in a shared CPU runtime. For the default checkpoint, the largest absolute probability difference against the separately saved reference logits was below 0.000001, with zero label changes. The sensor transforms were compared against the research implementation on synthetic observations with the original frozen encoders. Unit tests and a short two-stage training check exercise the portable implementation. The archived scores come from the original training runs.
