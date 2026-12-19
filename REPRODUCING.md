# Reproducing DSCE-Net

[Quick start](README.md) · [Model](dsce/model.py) · [Training](dsce/training.py) · [Metrics](dsce/metrics.py)

## What can be verified without datasets

Run `python verify.py` to verify the SHA-256 of every archived tensor dictionary, strict loading, finite parameters, output dimensions and the two training permutations. Run `python report.py` to recompute Tables 1, 2 and S2 for DSCE-Net from the included unit counts. These checks do not retrain the model or recreate frame-level predictions.

The reference training environment used Python 3.10, PyTorch 2.4.0, NumPy 1.26.4, CUDA 11.8 and an NVIDIA A100. The portable implementation uses eager execution in place of the original CUDA graph replay. The training constructor preserves the random draws of the original shared stem. Use `python verify.py --initial` in the reference Linux PyTorch 2.4.0 environment to compare the original CPU initialization hashes for the common parameters (the new retention coefficients start at zero). Bitwise initializer values can differ across PyTorch versions and platforms even when a trained checkpoint produces the same decisions.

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
python prepare.py data/source.csv --dino-repo external/dinov3 --dino-weights external/dinov3_vits16_pretrain_lvd1689m-08c60483.pth --acp-weights external/g1LivoxMapping_perframe.pt --device cuda --batch 12 --output data/source.npz
```

To reconstruct the 1,663 source frames, sort ORAD-3D training archives by stem. In each sequence, retain 13-digit millisecond timestamps with all five records present: RGB image, cloud, calibration, filled road mask and multi-segmentation JSON. Sort the matched timestamps and select `timestamps[offset::24]` with the following offset:

```python
import hashlib
offset = int.from_bytes(hashlib.sha256(archive.stem.encode()).digest()[:4], "big") % 24
```

Use the acquisition date in UTC+8 from each timestamp. Keep this row order and supply the selected observations in the CSV. The JSON is needed for matching the archive selection, but is not a model input. The paper cache used batches of 12 with CUDA bfloat16 autocast and stored visual features in float16. CPU extraction can differ numerically.

The adapter expects an ORAD-3D 1280 × 720 RGB image, little-endian float32 point records with five fields (XYZ, intensity and a fifth unused value), and calibration keys `lidar_R`, `lidar_T`, `cam_RT`, `cam_K`. Each calibration line contains a key, a colon and space-separated values. The ORAD-3D one-based camera projection and vehicle coordinates are specific to this dataset. Other sensors need their own calibration adapters.

The visual adapter resizes to 640 × 360, replicates 24 rows at the top and reads the normalized patch grid at block index 11. The geometry adapter keeps the nearest return per projected pixel. Its first 12 channels contain occupancy, log density, four depth statistics, three height statistics, transformed intensity and two grid coordinates. Its final four channels contain the projected lower height quartile and the keep, trim and drop probabilities of a frozen AME-2 scan encoder.

### Cache format

| NPZ key | Shape | Meaning |
|---|---|---|
| `r` | N × 384 × 24 × 40 | DINOv3 patch features. N × 24 × 40 × 384 is also accepted. |
| `l` | N × 16 × 24 × 40 | Camera-aligned geometric features |
| `date` | N | ISO dates or sortable integer group IDs, required for folds |
| `y` | N × 96 × 160 | Road count divided by 64 on ORAD-3D |
| `w` | N × 96 × 160 | Valid count divided by the same area |

For ORAD-3D, a cell covers 8 × 8 native pixels. Road is 255, background is 0 and 128 is ignored. Gray masks and identical per-channel copies are supported. Both masses have six zero rows of top padding. Use numeric arrays with finite values and non-object strings for dates. Inference requires only `r` and `l`. If supplying labels, provide both masses with $0 \\leq y \\leq w \\leq 1$. The loader holds the cache in host memory. For large inference sets, process smaller archives separately.

## Training and inference

```bash
python train.py data/source.npz --seed 1701 --fold 3 --device cuda --output runs/full-1701.pt
python train.py data/source.npz --seed 1701 --fold 0 --device cuda --output runs/fold0-1701.pt
python infer.py --input data/source.npz --fold 0 --checkpoint checkpoints/fold-0/seed-1701.pt --output outputs/fold0.npz
python infer.py --input data/scene.npz --device cuda --checkpoint checkpoints/full/seed-1701.pt --output outputs/scene.npz
```

- Replicate IDs are 1701, 2718, 3141, 5772 and 8119. The effective seed is `1000 * replicate + 1200 + 3 * fold`. Fold 3 trains on all 1,663 source frames. Folds 0 through 2 hold out every third sorted date starting at the fold index.
- Each stage starts a new AdamW optimizer with weight decay 0.01, batch size 16 and cosine decay to one tenth of the initial learning rate. For N training frames, the first phase has N updates (16 epochs) at initial rate 0.002. The second phase has ceil(14 N / 16) updates (14 epochs) at initial rate 0.0008. Each phase concatenates independently shuffled copies of the source indices to fill the last batch. The stage index starting at zero is added to the effective seed for the NumPy permutation generator.
- The loss combines mass-weighted binary cross entropy, soft Dice with coefficient 0.5, and quadrant and subregion objectives with coefficients 0.25 each. Both frozen encoders stay outside the optimization loop.
- The decoder emits 96 × 160 padded logits. Cropping the first six rows gives a 90 × 160 grid. A nonnegative logit is road. When using `--fold`, supply the entire source cache, including all dates, and select the checkpoint for that fold. Without `--fold`, inference uses every input row. Without `--checkpoint`, the corresponding seed-1701 weights are selected automatically. Run only on a cache whose date order and membership match those of the selected fold.

| Held-out fold | Acquisition dates in 2021 |
|---|---|
| 0 | Apr 30, May 07, Jun 08, Jun 12 |
| 1 | May 02, May 08, Jun 09, Jun 15 |
| 2 | May 06, May 09, Jun 11, Jun 19 |

## Evaluation

Road IoU equals TP divided by TP plus all errors. Background IoU replaces TP with TN. The binary mIoU averages both values. These counts use native pixel mass. Boundary IoU uses grid cells. Remove invalid and tied cells, then mark foreground cells within Chebyshev distance two of valid background. Compute the intersection and union of those inner bands for the prediction and reference. An empty denominator produces NaN.

For other image sizes, assign native pixels to grid cells by pixel center. Use the same divisor for the counts in all cells of a dataset so that all native pixels have equal mass. Supply separate caches to evaluate different splits.

| Setting | Evaluation units | Foreground and averaging |
|---|---|---|
| ORAD-3D | 1,663 frames across 12 dates | Pool counts per held-out date. Average the 12 scores equally. |
| Finnish Winter | 800 test and 200 validation frames | Nonzero mask. Pool a rural and a suburban sequence within each split, then give the two split scores equal weight. |
| A2D2 | 48 front-center frames from each of 21 drives | Pool the 1,008 frames. Use the road mapping below. |
| KITTI Road | 289 labeled training images | In the image plane, red indicates valid pixels and blue indicates road. Pool all images. |
| KITTI semantic subset | 32 frames from eight drives | Class 7 is road. The other 18 evaluation classes are background. Ignore the remaining labels. Pool across frames. |

For an A2D2 drive with N frames, index frame floor((2j + 1) N / 96) for j from 0 to 47. The foreground includes normal streets, drivable cobblestone, slow drive areas, speed bumps, zebra crossings, solid and dashed lines and painted driving instructions. Ignore the ego vehicle, blurred areas, rain dirt, sky and unknown colors. Other classes are background. Reflectance is zero for this dataset. In the KITTI semantic subset, all sampled trajectories were more than 100 m from the KITTI Road training locations.

The transfer checkpoints were trained on all source frames without target updates. Transfer scores were available during architecture development. These are retrospective comparisons. KITTI rows refer to labeled data, not leaderboard submissions.

### From counts to the paper tables

Each [CSV row](results/counts.csv) contains the setting, training seed, source split, anonymous unit number, frame count, correct road and background counts (`tp`, `tn`), total errors, and boundary intersection and union (`i2`, `u2`). Each seed contributes 120 rows. [report.py](report.py) checks the file digest and frame totals, aggregates counts as specified above and then averages over seeds before rounding. For the two winter splits, evaluate them separately before computing their mean.

This release covers the adaptive model rows. The provided raw-input adapter targets ORAD-3D. Replaying transfer predictions from raw observations additionally requires the corresponding datasets, frame selections and sensor-specific alignment.

## Verification

```bash
python verify.py
python report.py
python -m unittest discover -s tests -v
```

The 20 checkpoint files match the archived final state dictionaries byte for byte. In the original Linux PyTorch 2.4.0 runtime, the released model and the training implementation gave identical logits and auxiliary outputs for each checkpoint on the same two synthetic feature pairs. These checks validate the implementation and weight mapping independently of the archived benchmark counts.
