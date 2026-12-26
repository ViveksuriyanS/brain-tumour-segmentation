"""Synthetic scans, so the whole pipeline can be tested without downloading patient data."""

import json
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

NEW_NAMES = dict(t1="t1n", t1ce="t1c", t2="t2w", flair="t2f")


def _ball(shape, centre, radius, rng, rough=0.25):
    g = np.stack(np.meshgrid(*[np.arange(s) for s in shape], indexing="ij")).astype(np.float32)
    d = np.sqrt(sum(((g[i] - centre[i]) / radius[i]) ** 2 for i in range(3)))
    bumps = ndi.gaussian_filter(rng.standard_normal(shape), 4)
    return d + rough * bumps / bumps.std() * 0.3


def make_brats(out, n=24, size=64, seed=0, new_names=False):
    """BraTS-style MRI. new_names=True copies the file names and labels used from 2023."""
    rng = np.random.default_rng(seed)
    for k in range(n):
        shape, cid = (size, size, size - 8), (f"BraTS-SSA-{k:05d}-000" if new_names else f"BraTS2021_{k:05d}")
        brain = _ball(shape, np.array(shape) / 2, np.array(shape) * 0.42, rng, 0.05) < 1
        c = np.array(shape) / 2 + rng.uniform(-0.17, 0.17, 3) * shape
        d = _ball(shape, c, np.full(3, rng.uniform(0.1, 0.19) * size), rng)
        seg = np.zeros(shape, np.uint8)
        seg[(d < 1) & brain] = 2
        seg[(d < 0.65) & brain] = 4
        seg[(d < 0.38) & brain] = 1
        look = dict(
            t1=(1.0, 0.7, 0.85, 0.9),
            t1ce=(1.0, 0.6, 0.9, 1.7),
            t2=(1.0, 1.5, 1.45, 1.2),
            flair=(1.0, 1.2, 1.6, 1.35),
        )
        d_out = Path(out) / cid
        d_out.mkdir(parents=True, exist_ok=True)
        affine = np.diag([-1.0, -1.0, 1.0, 1.0])  # same orientation as real BraTS files
        for name, (b, ncr, ed, et) in look.items():
            v = np.select([seg == 1, seg == 2, seg == 4], [ncr, ed, et], b)
            tex = ndi.gaussian_filter(rng.standard_normal(shape), 5)
            v = ndi.gaussian_filter(v, 0.8) + 0.12 * tex / tex.std() + rng.normal(0, 0.12, shape)
            v = np.where(brain, np.maximum(v, 0.05) * rng.uniform(300, 900), 0)
            part = f"-{NEW_NAMES[name]}" if new_names else f"_{name}"
            nib.save(nib.Nifti1Image(v.astype(np.int16), affine), d_out / f"{cid}{part}.nii.gz")
        if new_names:
            seg[seg == 4] = 3
        nib.save(nib.Nifti1Image(seg, affine), d_out / f"{cid}{'-' if new_names else '_'}seg.nii.gz")


def make_ct(out, n=20, seed=1):
    """Organ + tumour CT in Decathlon format, with thick slices of varying spacing."""
    rng, out = np.random.default_rng(seed), Path(out)
    (out / "imagesTr").mkdir(parents=True, exist_ok=True)
    (out / "labelsTr").mkdir(exist_ok=True)
    items = []
    for k in range(n):
        shape, zoom = (72, 72, int(rng.integers(20, 30))), (1.5, 1.5, float(rng.choice([4.0, 5.0])))
        body = _ball(shape, np.array(shape) / 2, np.array(shape) * [0.46, 0.4, 1.2], rng, 0.03) < 1
        oc = np.array(shape) * [0.38, 0.5, 0.5] + rng.uniform(-3, 3, 3)
        organ = (_ball(shape, oc, np.array(shape) * [0.24, 0.24, 0.42], rng) < 1) & body
        pts = np.argwhere(ndi.binary_erosion(organ, iterations=4))
        tc, r = pts[rng.integers(len(pts))], rng.uniform(8, 14)
        tumour = (_ball(shape, tc, r / np.array(zoom), rng) < 1) & organ
        hu = np.select([tumour, organ, body], [45.0, 110.0, 20.0], -1000.0)
        hu = ndi.gaussian_filter(hu, 0.6) + rng.normal(0, 18, shape)
        lab = organ.astype(np.uint8) + tumour
        name, aff = f"organ_{k:03d}.nii.gz", np.diag([*zoom, 1.0])
        nib.save(nib.Nifti1Image(hu.astype(np.int16), aff), out / "imagesTr" / name)
        nib.save(nib.Nifti1Image(lab, aff), out / "labelsTr" / name)
        items.append(dict(image=f"./imagesTr/{name}", label=f"./labelsTr/{name}"))
    (out / "dataset.json").write_text(
        json.dumps(
            dict(
                name="SyntheticOrganCT",
                modality={"0": "CT"},
                labels={"0": "background", "1": "organ", "2": "cancer"},
                training=items,
            )
        )
    )
