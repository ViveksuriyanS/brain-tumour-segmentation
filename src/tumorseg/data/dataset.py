"""Random training patches read from the preprocessed cache."""

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .preprocessing import pad_value


class Patches(Dataset):
    """Random patches; a fixed share is centred on a tumour voxel, because tumour is rare."""

    def __init__(self, cache, ids, cfg, length, start=0):
        self.dir, self.ids, self.cfg, self.length = Path(cache), ids, cfg, length
        self.start = start  # samples already used before a resume

    def __len__(self):
        return self.length

    def __getitem__(self, i):
        rng = np.random.default_rng((self.cfg["seed"], self.start + i))  # the same run gives the same patches
        cid = self.ids[rng.integers(len(self.ids))]
        x = np.load(self.dir / f"{cid}_x.npy", mmap_mode="r")
        y = np.load(self.dir / f"{cid}_y.npy", mmap_mode="r")
        patch, shape = np.array(self.cfg["patch"]), np.array(x.shape[1:])
        centre = None
        if rng.random() < self.cfg["foreground_prob"]:
            with np.load(self.dir / f"{cid}.npz") as z:
                options = [z[k] for k in z.files if len(z[k])]
            if options:
                pts = options[rng.integers(len(options))]
                centre = pts[rng.integers(len(pts))].astype(int)
        room = np.maximum(shape - patch, 0)
        if centre is None:
            start = rng.integers(0, room + 1)
        else:
            start = np.clip(centre - patch // 2 + rng.integers(-patch // 8, patch // 8 + 1), 0, room)
        sl = tuple(slice(s, s + p) for s, p in zip(start, patch))
        xp, yp = np.array(x[(slice(None), *sl)], np.float32), np.array(y[(slice(None), *sl)], np.float32)
        gap = patch - np.array(xp.shape[1:])
        if gap.any():
            pad = [(0, 0)] + [(g // 2, g - g // 2) for g in gap]
            xp, yp = np.pad(xp, pad, constant_values=pad_value(xp, self.cfg)), np.pad(yp, pad)
        return torch.from_numpy(xp), torch.from_numpy(yp)
