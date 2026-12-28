"""Whole-scan prediction, returned in the original scan geometry."""

from itertools import product
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage as ndi

from ..data.io import load_image, save_label
from ..data.preprocessing import pad_value, preprocess, resample
from ..models.unet import build_model


def pick_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_model(ckpt, device=None):
    device = device or pick_device()
    state = torch.load(ckpt, map_location="cpu", weights_only=True)
    model = build_model(state["cfg"])
    model.load_state_dict(state["model"])
    return model.to(device).eval(), state["cfg"], state["stats"], device


def seen_ids(ckpt):
    """Scans the model was trained on or chosen with."""
    state = torch.load(ckpt, map_location="cpu", weights_only=True)
    if not state.get("seen_complete", "seen" in state):
        print(
            f"Warning: {ckpt}, or a model it started from, does not list all its training scans. "
            "Check for shared patients yourself."
        )
    return state.get("seen", [])


def _starts(size, patch):
    if size <= patch:
        return [0]
    n = int(np.ceil((size - patch) / (patch / 2))) + 1
    return np.linspace(0, size - patch, n).round().astype(int).tolist()


@torch.no_grad()
def sliding_window(model, x, patch, device, tta=False, fill=0.0):
    """x: (C,X,Y,Z) tensor -> region probabilities. Overlapping patches, centre-weighted.

    fill pads scans smaller than a patch, and must match the padding used in training (pad_value).
    """
    shape = x.shape[1:]
    gap = [max(p - s, 0) for p, s in zip(patch, shape)]
    x = F.pad(x, [v for g in reversed(gap) for v in (g // 2, g - g // 2)], value=fill)
    axes = [torch.exp(-0.5 * ((torch.arange(p) - (p - 1) / 2) / (p / 8)) ** 2) for p in patch]
    w = (axes[0][:, None, None] * axes[1][None, :, None] * axes[2][None, None, :]).clamp_min(1e-3)
    flips = [[a for a, f in zip((2, 3, 4), c) if f] for c in product((0, 1), repeat=3)] if tta else [[]]
    out, norm = None, torch.zeros(x.shape[1:])
    for s in product(*[_starts(d, p) for d, p in zip(x.shape[1:], patch)]):
        sl = tuple(slice(a, a + p) for a, p in zip(s, patch))
        xb = x[(slice(None), *sl)][None].to(device)
        prob = 0
        for f in flips:
            with torch.autocast("cuda", enabled=device == "cuda"):
                o = model(xb.flip(f) if f else xb)
            prob = prob + torch.sigmoid(o.float()).flip(f) if f else prob + torch.sigmoid(o.float())
        prob = (prob / len(flips))[0].cpu()
        out = torch.zeros(prob.shape[0], *x.shape[1:]) if out is None else out
        out[(slice(None), *sl)] += prob * w
        norm[sl] += w
    out /= norm
    return out[(slice(None), *[slice(g // 2, g // 2 + s) for g, s in zip(gap, shape)])]


def clean(masks, cfg, spacing):
    for r, name in enumerate(cfg["regions"]):
        limit = cfg["min_component_mm3"].get(name, 0) / float(np.prod(spacing))
        if limit and masks[r].any():
            lab, n = ndi.label(masks[r])
            size = np.bincount(lab.ravel())
            size[0] = 0
            masks[r] = (size >= limit)[lab]
    return masks


def merge(masks, cfg):
    names, out = list(cfg["regions"]), np.zeros(masks.shape[1:], np.uint8)
    for region, value in cfg["write_order"]:
        out[masks[names.index(region)] > 0] = value
    return out


def predict_case(model, cfg, stats, device, paths, tta=False):
    img, spacing, ref = load_image(paths)
    x, geo = preprocess(img, spacing, cfg, stats)
    prob = sliding_window(model, torch.from_numpy(x), cfg["patch"], device, tta, pad_value(x, cfg)).numpy()
    crop = resample(prob, geo["native"]) > 0.5
    label = np.zeros(img.shape[1:], np.uint8)
    label[tuple(geo["box"])] = merge(clean(crop, cfg, spacing), cfg)
    return label, img, spacing, ref


def volumes_ml(label, cfg, spacing):
    return {r: float(np.isin(label, v).sum() * np.prod(spacing) / 1000) for r, v in cfg["regions"].items()}


def predict_to_file(ckpt, paths, out, tta=True):
    if Path(out).resolve() in {Path(p).resolve() for p in paths}:
        raise ValueError("--out would overwrite one of the input scans")
    model, cfg, stats, dev = load_model(ckpt)
    label, _, spacing, ref = predict_case(model, cfg, stats, dev, paths, tta)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    save_label(label, ref, out)
    return volumes_ml(label, cfg, spacing)
