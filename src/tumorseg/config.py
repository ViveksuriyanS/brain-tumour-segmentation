"""Config loading, defaults and automatic planning for a new dataset."""

import json
from pathlib import Path

import nibabel as nib
import numpy as np
import yaml

DEFAULTS = dict(
    layout="brats",  # brats: one folder per case | msd: dataset.json + imagesTr/labelsTr
    channels=["t1", "t1ce", "t2", "flair"],
    separator="_",  # between case name and scan type: "_" up to 2021, "-" from 2023
    regions={},  # name -> list of label values that make up the region
    label_names={},  # label value -> name shown in picture legends
    write_order=[],  # [[region, label], ...] later entries overwrite earlier ones
    spacing=None,  # resample to this voxel size in mm; null keeps the original
    normalise="zscore",  # zscore (MRI, inside the brain/body) | ct (Hounsfield units)
    patch=[128, 128, 128],
    batch=2,
    base_width=32,
    max_width=320,
    iterations=25000,
    val_every=1000,
    val_cases=16,
    lr=5e-4,
    weight_decay=1e-4,
    foreground_prob=0.5,
    workers=2,
    seed=42,
    split=[0.8, 0.1, 0.1],
    group_regex=None,  # first capture group = patient ID, when a patient has several scans
    min_component_mm3={},  # region -> drop predicted blobs smaller than this
)


def load_config(path):
    user = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    unknown = set(user) - set(DEFAULTS) - {"name"}
    if unknown:
        raise ValueError(f"Unknown config keys: {sorted(unknown)}")
    cfg = {**DEFAULTS, **user}
    for key, default in DEFAULTS.items():
        if isinstance(default, float):  # YAML reads "1e-4" as text
            cfg[key] = float(cfg[key])
    if not cfg["regions"] or not cfg["write_order"]:
        raise ValueError("Config needs both 'regions' and 'write_order'")
    missing = {r for r, _ in cfg["write_order"]} ^ set(cfg["regions"])
    if missing:
        raise ValueError(f"'regions' and 'write_order' disagree on: {sorted(missing)}")
    if abs(sum(cfg["split"]) - 1) > 1e-6:
        raise ValueError("'split' must add up to 1")
    return cfg


def plan_strides(patch, spacing, max_stages=5):
    """Halve each axis while it stays >= 4 voxels; coarse axes wait for fine ones to catch up."""
    dims, sp, out = list(patch), list(spacing), []
    for _ in range(max_stages):
        can = [d % 2 == 0 and d // 2 >= 4 for d in dims]
        if not any(can):
            break
        finest = min(s for s, c in zip(sp, can) if c)
        step = [2 if c and s < 2 * finest else 1 for s, c in zip(sp, can)]
        dims = [d // k for d, k in zip(dims, step)]
        sp = [s * k for s, k in zip(sp, step)]
        out.append(step)
    return out


def plan_patch(median_shape, budget=128**3):
    """Largest patch with the scan's proportions that fits the voxel budget."""
    shape = np.array(median_shape, float)
    # Scale the long axes first so thin scans keep their full depth.
    lo, hi = 1.0, float(shape.max())
    for _ in range(50):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if np.minimum(shape, mid).prod() <= budget else (lo, mid)
    patch = []
    for d in np.minimum(shape, lo):
        m = 32 if d >= 64 else 16 if d >= 32 else 8
        patch.append(int(max(m, round(d / m) * m)))
    while np.prod(patch) > budget * 1.1:
        i = int(np.argmax(patch))
        patch[i] -= 32 if patch[i] > 64 else 16
    return patch


def auto_config(data_dir, out, base=None, force=False):
    """Write a config for any dataset in Medical Segmentation Decathlon format."""
    if Path(out).exists() and not force:
        raise FileExistsError(f"{out} already exists. Choose another --out, or add --force to replace it.")
    data_dir = Path(data_dir)
    meta_file = data_dir / "dataset.json"
    if not meta_file.exists():
        raise FileNotFoundError(f"{meta_file} not found. 'auto' needs dataset.json, imagesTr and labelsTr.")
    meta = json.loads(meta_file.read_text())
    if "training" not in meta:
        raise ValueError("dataset.json needs a 'training' list (Medical Segmentation Decathlon format)")
    mods = meta.get("modality") or meta.get("channel_names")
    channels = [str(mods[k]) for k in sorted(mods, key=int)]
    # Decathlon stores {"1": "liver"}; some datasets store {"liver": 1}.
    labels = {}
    for k, v in meta["labels"].items():
        val, name = (int(k), v) if str(k).isdigit() else (v, k)
        if val not in (0, "0"):
            labels[int(val)] = str(name).lower().replace(" ", "_")

    spacings, shapes = [], []
    for item in meta["training"][:200]:
        img = nib.as_closest_canonical(nib.load(data_dir / item["image"]))
        spacings.append(img.header.get_zooms()[:3])
        shapes.append(img.shape[:3])
    spacing = np.median(spacings, axis=0)
    new_shapes = np.array(shapes) * np.array(spacings) / spacing

    lesion = [v for v, n in labels.items() if any(w in n for w in ("tumo", "cancer", "lesion"))]
    if len(labels) == 2 and len(lesion) == 1:
        # Organ + tumour: a tumour voxel also belongs to the organ.
        organ = next(v for v in labels if v not in lesion)
        regions = {f"{labels[organ]}_incl_tumour": sorted(labels), labels[lesion[0]]: lesion}
        order = [[f"{labels[organ]}_incl_tumour", organ], [labels[lesion[0]], lesion[0]]]
    else:
        regions = {n: [v] for v, n in sorted(labels.items())}
        order = [[n, v] for v, n in sorted(labels.items())]

    cfg = dict(
        name=meta.get("name", data_dir.name),
        layout="msd",
        channels=channels,
        regions=regions,
        label_names={v: n.replace("_", " ").capitalize() for v, n in sorted(labels.items())},
        write_order=order,
        spacing=[round(float(s), 4) for s in spacing],
        normalise="ct" if "ct" in channels[0].lower() else "zscore",
        patch=plan_patch(np.median(new_shapes, axis=0)),
    )
    cfg.update(base or {})
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return cfg
