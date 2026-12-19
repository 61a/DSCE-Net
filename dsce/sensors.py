"""Optional ORAD-3D input adapter. Frozen models must be supplied separately."""
from pathlib import Path
import hashlib

import numpy as np
import torch
from torch.nn import functional as F

DINO_SHA = "08c60483bc63c04f533611e34bf70b120eedb7240f469bc16e9e20bf344b941d"
ACP_SHA = "04a4e8ed88b8aa669e2c48e774267fe5535ac9f94aa83003de64c2cecffdcc98"


def checked(path, expected):
    path = Path(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Unexpected upstream checkpoint digest for {path.name}")
    return str(path.resolve())


def load_visual(local_repo, weights, device):
    """Use a trusted local checkout of the official DINOv3 implementation."""
    path = checked(weights, DINO_SHA)
    net = torch.hub.load(str(local_repo), "dinov3_vits16", source="local", pretrained=False)
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    return net.requires_grad_(False).eval().to(device)


def visual(rgb, encoder, device="cpu"):
    """Return the normalized DINOv3 patch features for one RGB image."""
    return visual_batch([rgb], encoder, device)[0]


@torch.inference_mode()
def visual_batch(images, encoder, device="cpu", *, bgr=False):
    """Encode one batch of RGB images or OpenCV BGR arrays in input order."""
    import cv2

    def resize(image):
        small = cv2.resize(image, (640, 360), interpolation=cv2.INTER_AREA)
        if bgr:
            small = small[:, :, ::-1]
        return np.pad(small, ((24, 0), (0, 0), (0, 0)), mode="edge")

    padded = np.stack([resize(image) for image in images])
    x = torch.as_tensor(padded, device=device).permute(0, 3, 1, 2).float() / 255
    x = (x - x.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]) / x.new_tensor(
        [0.229, 0.224, 0.225])[None, :, None, None]
    kind = x.device.type
    with torch.autocast(device_type=kind, dtype=torch.bfloat16, enabled=kind == "cuda"):
        (patches,) = encoder.get_intermediate_layers(x, n=[11], reshape=True, norm=True)
    if patches.shape != (len(padded), 384, 24, 40):
        raise ValueError("Unexpected visual token grid")
    features = patches.half().cpu().numpy()
    if not np.isfinite(features).all():
        raise ValueError("Nonfinite visual features")
    return features


def acp_logits(weights):
    """Read folded filters from the pinned AME-2 scan model for Q25 inputs."""
    model = torch.jit.load(checked(weights, ACP_SHA), map_location="cpu")
    _, tensors = model._c.code_with_constants
    params = [(tensors[f"c{2*i}"], tensors[f"c{2*i+1}"]) for i in range(9)]

    def conv(x, layer, dilation=1):
        kernel, bias = params[layer]
        return F.conv2d(x, kernel, bias, padding=(kernel.shape[-1] // 2) * dilation,
                        dilation=dilation)

    @torch.inference_mode()
    def forward(height):
        x = torch.where(torch.isfinite(height), height.clamp(-2.89, 2), -3.0)[None, None]
        skip = conv(conv(x, 0).relu(), 1).relu()
        x = skip
        for layer, dilation in enumerate((2, 2, 4, 4), start=2):
            x = conv(x, layer, dilation).relu()
        x = conv(torch.cat((x, skip), 1), 6).relu()
        return conv(conv(x, 7).relu(), 8)[0]

    return forward


def q25_grid(xyz):
    """Height quantile for cells with at least four returns in vehicle coordinates."""
    origin = np.array([-5.0, 6.0])
    shape = (20, 24)
    valid = ((xyz[:, :2] >= origin).all(1) & (xyz[:, :2] < [5, 18]).all(1)
             & (xyz[:, 2] >= -4) & (xyz[:, 2] < 3))
    points = xyz[valid]
    grid = np.full(shape, np.nan, dtype=np.float32)
    if len(points):
        cells = np.floor((points[:, :2] - origin) / 0.5).astype(np.intp)
        ids = np.ravel_multi_index(cells.T, shape)
        order = np.lexsort((points[:, 2], ids))
        keys, start, n = np.unique(ids[order], return_index=True, return_counts=True)
        z = points[order, 2]
        t = 0.25 * (n - 1)
        lo, hi = np.floor(t).astype(int), np.ceil(t).astype(int)
        a, b = z[start + lo], z[start + hi]
        grid.flat[keys[n >= 4]] = (a + (t - lo) * (b - a))[n >= 4]
    return grid


def project(points, calib):
    transform = calib["cam_RT"].reshape(4, 4)
    camera = points @ transform[:3, :3].T + transform[:3, 3]
    ids = np.flatnonzero((camera[:, 2] > 0.2) & (camera[:, 2] < 256))
    depth = camera[ids, 2]
    uvw = camera[ids] @ calib["cam_K"].reshape(3, 3).T
    u, v = (np.rint(uvw[:, :2] / depth[:, None]).astype(np.int32) - 1).T
    ok = (u >= 0) & (v >= 0) & (u < 1280) & (v < 720)
    return ids[ok], u[ok], v[ok], depth[ok]


def cells(u, v):
    return ((v + 48) // 32) * 40 + u // 32


def statistics(idx, depth, height, intensity):
    n = np.bincount(idx, minlength=960)

    def mean(values):
        return np.bincount(idx, weights=values, minlength=960) / np.maximum(n, 1)

    def moments(values):
        avg = mean(values)
        std = np.sqrt(np.maximum(0, mean(values.astype(np.float64) ** 2) - avg ** 2))
        lo, hi = np.full(960, np.inf), np.full(960, -np.inf)
        np.minimum.at(lo, idx, values)
        np.maximum.at(hi, idx, values)
        lo[n == 0] = hi[n == 0] = 0
        return avg, std, lo, hi

    d, ds, dmin, dmax = moments(depth)
    h, hs, hmin, hmax = moments(height)
    x = ((np.arange(960) % 40 + 0.5) / 40) * 2 - 1
    y = ((np.arange(960) // 40 + 0.5) / 24) * 2 - 1
    return np.stack([
        n > 0, np.log1p(n) / np.log1p(1024),
        np.log1p(d) / 5, np.log1p(ds) / 4, np.log1p(dmin) / 5, np.log1p(dmax) / 5,
        np.clip(h / 3, -2, 2), np.log1p(hs), np.log1p(hmax - hmin),
        np.arcsinh(mean(intensity)) / 6, x, y,
    ])


def geometry(points, calib, encoder):
    """ORAD LiDAR returns, ORAD calibration arrays, frozen height-to-logit function."""
    points = points[np.isfinite(points[:, :4]).all(axis=1)]
    xyz = points[:, :3] @ calib["lidar_R"].reshape(3, 3).T + calib["lidar_T"]
    ids, u, v, depth = project(xyz, calib)
    pixel = 1280 * v + u
    order = np.lexsort((depth, pixel))
    use = order[np.r_[True, np.diff(pixel[order]) != 0]] if len(order) else order
    direct = statistics(cells(u[use], v[use]), depth[use], xyz[ids[use], 2], points[ids[use], 3])

    heights = q25_grid(xyz)
    prob = (encoder(torch.from_numpy(heights)) / 0.10).softmax(0).numpy()
    keep = np.isfinite(heights)
    i, j = np.nonzero(keep)
    centers = np.column_stack((-5 + (i + 0.5) * 0.5, 6 + (j + 0.5) * 0.5, heights[keep]))
    ids, u, v, _ = project(centers.astype(np.float32), calib)
    idx = cells(u, v)
    evidence = np.concatenate((heights[None] / 3, prob))[:, keep][:, ids]
    mass = np.maximum(1, np.bincount(idx, minlength=960))
    bev = np.stack([np.bincount(idx, row, minlength=960) / mass for row in evidence])
    return np.concatenate((direct, bev)).astype(np.float32).reshape(16, 24, 40)


def labels(mask):
    """Pack 720 x 1280 native ORAD labels into aligned, normalized output cell masses."""
    if mask.ndim == 3:
        if not np.all(mask == mask[:, :, :1]):
            raise ValueError("Expected identical channels in the ORAD road mask")
        mask = mask[:, :, 0]
    if mask.shape != (720, 1280) or not np.isin(mask, [0, 128, 255]).all():
        raise ValueError("Expected a 720 x 1280 ORAD road mask with values 0, 128, 255")

    def pack(flag):
        cells = flag.reshape(90, 8, 160, 8).mean((1, 3), dtype=np.float32)
        return np.pad(cells, ((6, 0), (0, 0)))

    return pack(mask == 255), pack(mask != 128)
