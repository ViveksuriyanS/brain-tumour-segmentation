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


def bootstrap_ci(values, patients=None, n=2000, seed=0):
    """95% range of the mean. Resamples patients, not scans, because one person's scans are alike."""
    v = np.asarray(values, float)
    who = np.arange(len(v)) if patients is None else np.unique(np.asarray(patients), return_inverse=True)[1]
    v, who = v[~np.isnan(v)], who[~np.isnan(v)]
    if len(v) == 0:
        return np.nan, np.nan
    who = np.unique(who, return_inverse=True)[1]
    total, count = np.bincount(who, v), np.bincount(who)
    pick = np.random.default_rng(seed).integers(len(count), size=(n, len(count)))
    return tuple(np.percentile(total[pick].sum(1) / count[pick].sum(1), [2.5, 97.5]))
