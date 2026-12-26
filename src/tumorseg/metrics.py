"""Metrics used in the BraTS challenge, plus voxel accuracy to show why it misleads."""

import numpy as np
from scipy import ndimage as ndi

HD_MISS = 373.13  # BraTS penalty when a region is missed or invented entirely


def dice(p, t):
    s = p.sum() + t.sum()
    return 1.0 if s == 0 else float(2 * np.logical_and(p, t).sum() / s)


def hd95(p, t, spacing):
    """95th percentile of the distance between the two surfaces, in mm (0 is perfect)."""
    if not p.any() and not t.any():
        return 0.0
    if not p.any() or not t.any():
        return HD_MISS
    idx = np.argwhere(p | t)
    box = tuple(slice(max(a - 1, 0), b + 2) for a, b in zip(idx.min(0), idx.max(0)))
    p, t = np.pad(p[box], 1), np.pad(t[box], 1)
    ps, ts = p & ~ndi.binary_erosion(p), t & ~ndi.binary_erosion(t)
    to_t = ndi.distance_transform_edt(~ts, sampling=spacing)[ps]
    to_p = ndi.distance_transform_edt(~ps, sampling=spacing)[ts]
    return float(max(np.percentile(to_t, 95), np.percentile(to_p, 95)))


def region_metrics(p, t, spacing):
    p, t = p.astype(bool), t.astype(bool)
    tp, ml = np.logical_and(p, t).sum(), float(np.prod(spacing)) / 1000
    return dict(
        dice=dice(p, t),
        hd95_mm=hd95(p, t, spacing),
        sensitivity=float(tp / t.sum()) if t.any() else np.nan,
        precision=float(tp / p.sum()) if p.any() else np.nan,
        volume_true_ml=float(t.sum() * ml),
        volume_pred_ml=float(p.sum() * ml),
        voxel_accuracy=float((p == t).mean()),
        accuracy_if_predicting_nothing=float(1 - t.mean()),
    )


def bootstrap_ci(values, n=2000, seed=0):
    v = np.asarray(values, float)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return np.nan, np.nan
    means = np.random.default_rng(seed).choice(v, (n, len(v))).mean(1)
    return tuple(np.percentile(means, [2.5, 97.5]))
