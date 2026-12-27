"""Read and write NIfTI volumes without losing their orientation."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np

RAS = nib.orientations.axcodes2ornt("RAS")


def _open(path):
    """Read unzipped files whole: on network drives (Kaggle inputs) nibabel is about ten times slower."""
    if str(path).endswith(".nii"):
        return nib.Nifti1Image.from_bytes(Path(path).read_bytes())
    return nib.load(path)


def load_image(paths):
    """Return (C,X,Y,Z) float32 in RAS orientation, voxel spacing, and what is needed to undo it."""
    vols, ref = [], None
    with ThreadPoolExecutor() as pool:
        files = list(pool.map(_open, paths))
    for p, orig in zip(paths, files):
        img = nib.as_closest_canonical(orig)
        arr = np.asarray(img.dataobj, dtype=np.float32)
        vols += [arr] if arr.ndim == 3 else [arr[..., i] for i in range(arr.shape[3])]
        if ref is None:
            ref = dict(affine=orig.affine, spacing=np.array(img.header.get_zooms()[:3], float))
        elif not np.allclose(orig.affine, ref["affine"], atol=1e-2):
            raise ValueError(f"{Path(p).name} is not aligned with the first scan; co-register them first")
    if len({v.shape for v in vols}) != 1:
        raise ValueError(f"Scans have different shapes: {[v.shape for v in vols]}")
    return np.nan_to_num(np.stack(vols)), ref["spacing"], ref


def load_label(path):
    img = nib.as_closest_canonical(_open(path))
    return np.rint(np.asarray(img.dataobj, dtype=np.float32)).astype(np.uint8)


def save_label(arr_ras, ref, path):
    back = nib.orientations.ornt_transform(RAS, nib.io_orientation(ref["affine"]))
    arr = nib.orientations.apply_orientation(arr_ras, back).astype(np.uint8)
    nib.save(nib.Nifti1Image(arr, ref["affine"]), path)
