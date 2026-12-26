"""Crop, resample, normalise and cache scans."""

import json
import shutil
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .cases import find_cases, make_splits
from .io import load_image, load_label


def resample(arr, shape, nearest=False):
    if tuple(arr.shape[1:]) == tuple(shape):
        return arr
    t = torch.from_numpy(arr.astype(np.float32))[None]
    kw = dict(mode="nearest-exact") if nearest else dict(mode="trilinear", align_corners=False)
    return F.interpolate(t, size=tuple(int(s) for s in shape), **kw)[0].numpy().astype(arr.dtype)


def preprocess(img, spacing, cfg, stats):
    """Crop empty border, resample, normalise. Returns the array and geometry to undo it."""
    if len(cfg["channels"]) != img.shape[0]:
        raise ValueError(f"Expected {len(cfg['channels'])} channels {cfg['channels']}, got {img.shape[0]}")
    box = [slice(0, s) for s in img.shape[1:]]
    if cfg["normalise"] == "zscore":
        mask = (img != 0).any(0)
        if not mask.any():
            raise ValueError("The scan is empty")
        for ax in range(3):
            hit = np.flatnonzero(mask.any(tuple(a for a in range(3) if a != ax)))
            box[ax] = slice(int(hit[0]), int(hit[-1]) + 1)
    img = img[(slice(None), *box)]
    native = img.shape[1:]
    if cfg["spacing"]:
        shape = np.maximum(1, np.rint(np.array(native) * spacing / np.array(cfg["spacing"]))).astype(int)
        img = resample(img, shape)
    out = np.empty_like(img)
    for c, ch in enumerate(img):
        if cfg["normalise"] == "ct":
            s = stats[c]
            out[c] = (np.clip(ch, s["lo"], s["hi"]) - s["mean"]) / s["std"]
        else:
            body = ch[ch != 0]
            out[c] = np.where(ch != 0, (ch - body.mean()) / (body.std() + 1e-6), 0) if body.size else 0
    return out, dict(box=box, native=native)


def to_regions(label, cfg):
    return np.stack([np.isin(label, v) for v in cfg["regions"].values()]).astype(np.uint8)


def intensity_stats(cases, n_channels, seed):
    """CT window and scaling, measured inside labelled tissue of TRAINING cases only."""
    rng, pool = np.random.default_rng(seed), [[] for _ in range(n_channels)]
    for c in cases:
        img, _, _ = load_image(c["images"])
        fg = load_label(c["label"]) > 0
        for i in range(n_channels):
            v = img[i][fg]
            if v.size:
                pool[i].append(rng.choice(v, min(v.size, 10000), replace=False))
    out = []
    for p in pool:
        p = np.concatenate(p)
        lo, hi = np.percentile(p, [0.5, 99.5])
        p = np.clip(p, lo, hi)
        out.append(dict(lo=float(lo), hi=float(hi), mean=float(p.mean()), std=float(p.std() + 1e-6)))
    return out


def prepare(data_dir, work, cfg):
    """Preprocess every case once and cache it, so training reads small memory-mapped patches."""
    work, cache = Path(work), Path(work) / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    cases = find_cases(data_dir, cfg)
    split_file = work / "splits.json"
    if split_file.exists():
        splits = json.loads(split_file.read_text())
        if sorted(i for s in splits.values() for i in s) != [c["id"] for c in cases]:
            raise ValueError(f"{split_file} was made for a different set of cases. Use a new --work folder.")
    else:
        splits = make_splits(cases, cfg)
        split_file.write_text(json.dumps(splits, indent=1))
    (work / "cases.json").write_text(json.dumps(cases, indent=1))
    stats_file, stats = work / "stats.json", None
    if cfg["normalise"] == "ct":
        if not stats_file.exists():
            train = set(splits["train"])
            s = intensity_stats([c for c in cases if c["id"] in train], len(cfg["channels"]), cfg["seed"])
            stats_file.write_text(json.dumps(s))
        stats = json.loads(stats_file.read_text())
    known = {0} | {v for vals in cfg["regions"].values() for v in vals}
    rng = np.random.default_rng(cfg["seed"])
    test = set(splits["test"])
    todo = [c for c in cases if c["id"] not in test and not (cache / f"{c['id']}.npz").exists()]
    for i, c in enumerate(todo):
        img, spacing, _ = load_image(c["images"])
        lab = load_label(c["label"])
        if lab.shape != img.shape[1:]:
            raise ValueError(f"{c['id']}: label shape {lab.shape} differs from image {img.shape[1:]}")
        extra = set(np.unique(lab).tolist()) - known
        if extra:
            raise ValueError(f"{c['id']}: label values {extra} are not in the config's regions")
        x, geo = preprocess(img, spacing, cfg, stats)
        y = resample(to_regions(lab[tuple(geo["box"])], cfg), x.shape[1:], nearest=True)
        if i == 0:
            need, free = (x.nbytes / 2 + y.nbytes) * len(todo), shutil.disk_usage(cache).free
            print(f"Cache needs about {need / 1e9:.1f} GB; {free / 1e9:.0f} GB free")
            if need > free * 0.95:
                raise OSError("Not enough disk space: use fewer cases (--limit) or another --work folder")
        np.save(cache / f"{c['id']}_x.npy", x.astype(np.float16))
        np.save(cache / f"{c['id']}_y.npy", y)
        coords = {}
        for r, m in enumerate(y):
            idx = np.argwhere(m)
            coords[str(r)] = idx[rng.choice(len(idx), min(len(idx), 5000), replace=False)].astype(np.int16)
        np.savez(cache / f"{c['id']}.npz", **coords)  # written last = case is complete
        if i % 25 == 0:
            print(f"  prepared {i + 1}/{len(todo)}", flush=True)
    print({k: len(v) for k, v in splits.items()}, "cases per split")
    return splits
