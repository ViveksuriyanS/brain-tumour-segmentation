"""Read and write NIfTI volumes without losing their orientation."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np

RAS = nib.orientations.axcodes2ornt("RAS")


def _open(path):
    """Read unzipped files whole: on network drives (Kaggle inputs) nibabel is about ten times slower."""
    if str(path).endswith(".nii"):
        data = Path(path).read_bytes()
        if 348 in (int.from_bytes(data[:4], "little"), int.from_bytes(data[:4], "big")):  # NIfTI-1
            return nib.Nifti1Image.from_bytes(data)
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
    lab = np.rint(np.asarray(img.dataobj, dtype=np.float32))
    if lab.min() < 0 or lab.max() > 255:
        raise ValueError(f"{Path(path).name} has label values outside 0-255")
    return lab.astype(np.uint8)


def _grid(path):
    """Shape and position after turning to the standard orientation, read from the header alone."""
    img = nib.load(path)
    turn = nib.io_orientation(img.affine)
    shape = [0, 0, 0]
    for axis, (to, _) in enumerate(turn):
        shape[int(to)] = img.shape[axis]
    affine = img.affine @ nib.orientations.inv_ornt_aff(turn, img.shape[:3])
    return (*shape, *img.shape[3:]), affine


def check_label(case, cfg):
    """Load a case's label after checking that it lies on the scan and uses only known values."""
    # Compare them the way they are used: turned to the same orientation.
    (shape, affine), (seg_shape, seg_affine) = _grid(case["images"][0]), _grid(case["label"])
    if seg_shape != shape[:3]:
        raise ValueError(f"{case['id']}: label shape {seg_shape} differs from image {shape[:3]}")
    if not np.allclose(affine, seg_affine, atol=0.1):
        raise ValueError(f"{case['id']}: the label is not aligned with the scan")
    lab = load_label(case["label"])
    extra = set(np.unique(lab).tolist()) - {0} - {v for vals in cfg["regions"].values() for v in vals}
    if extra:
        raise ValueError(f"{case['id']}: label values {extra} are not in the config's regions")
    return lab


def save_label(arr_ras, ref, path):
    back = nib.orientations.ornt_transform(RAS, nib.io_orientation(ref["affine"]))
    arr = nib.orientations.apply_orientation(arr_ras, back).astype(np.uint8)
    nib.save(nib.Nifti1Image(arr, ref["affine"]), path)
