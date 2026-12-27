import tarfile

import nibabel as nib
import numpy as np
import pytest
import torch

from tumorseg.data.augment import augment
from tumorseg.data.cases import make_splits
from tumorseg.data.download import download_brats
from tumorseg.data.io import load_image, load_label, save_label
from tumorseg.data.preprocessing import prepare
from tumorseg.metrics import dice


@pytest.mark.parametrize("codes", ["RAS", "LPS", "LPI", "PIR", "SLA"])
def test_mask_returns_to_original_orientation(tmp_path, codes):
    """A left/right flip here would silently put the tumour on the wrong side."""
    lab = np.zeros((10, 12, 14), np.uint8)
    lab[1:3, 2:6, 3:9] = 4
    ornt = nib.orientations.axcodes2ornt(codes)
    base = nib.Nifti1Image(lab, np.diag([1.0, 1.5, 2.0, 1]))
    img = base.as_reoriented(nib.orientations.ornt_transform(nib.orientations.axcodes2ornt("RAS"), ornt))
    nib.save(img, tmp_path / "a.nii.gz")
    save_label(load_label(tmp_path / "a.nii.gz"), dict(affine=img.affine), tmp_path / "b.nii.gz")
    back = nib.load(tmp_path / "b.nii.gz")
    assert np.array_equal(np.asarray(back.dataobj), np.asarray(img.dataobj))
    assert np.allclose(back.affine, img.affine)


def test_splits_keep_each_patient_in_one_set():
    cases = [dict(id=f"p{p:02d}_scan{s}") for p in range(20) for s in range(3)]
    s = make_splits(cases, dict(group_regex=r"(p\d+)_", seed=1, split=[0.8, 0.1, 0.1]))
    sets = [{i[:3] for i in s[k]} for k in ("train", "val", "test")]
    assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
    assert sum(len(v) for v in s.values()) == 60


def test_unpacks_kaggle_archives(brats, tmp_path):
    src = tmp_path / "kaggle"
    src.mkdir()
    dirs = sorted(brats.iterdir())
    for name, group in [("BraTS2021_Training_Data.tar", dirs[:7]), ("BraTS2021_00007.tar", dirs[7:])]:
        with tarfile.open(src / name, "w") as t:
            for d in group:
                t.add(d, arcname=d.name)
    out = download_brats(tmp_path / "all", source=src)
    assert len(list(out.rglob("*_seg.nii.gz"))) == 8
    assert len(list(download_brats(tmp_path / "some", limit=3, source=src).rglob("*_seg.nii.gz"))) == 3


def test_uses_unpacked_files_and_respects_limit(brats, tmp_path):
    out = download_brats(tmp_path / "linked", limit=3, source=brats)
    assert len(list(out.rglob("*_seg.nii.gz"))) == 3
    assert len(list(out.rglob("*_flair.nii.gz"))) == 3


def test_unknown_label_is_reported(brats, tmp_path, cfg):
    cfg["regions"] = {"WT": [1, 2], "TC": [1], "ET": [1]}
    with pytest.raises(ValueError, match="not in the config"):
        prepare(brats, tmp_path / "w", cfg)


def test_rotation_keeps_real_size_when_voxels_are_not_cubes(monkeypatch):
    sp = (1.0, 1.0, 2.5)
    g = torch.stack(torch.meshgrid(*[torch.arange(n) - (n - 1) / 2 for n in (64, 48, 24)], indexing="ij"))
    r = torch.sqrt(sum((g[i] * sp[i]) ** 2 for i in range(3)))
    y = (r < 15).float()[None, None]
    vals = iter([0.0, 0.9, 0.9, 0.9, 0.4] + [0.9] * 3)  # warp on, three rotations, zoom = 1, no flips
    real = torch.rand
    monkeypatch.setattr(
        torch, "rand", lambda *s, **k: torch.tensor([next(vals)]) if s == (1,) else real(*s, **k)
    )
    _, out = augment(y.clone(), y, sp)
    assert dice(out.numpy() > 0, y.numpy() > 0) > 0.95  # a sphere stays the same sphere


def test_unzipped_files_load_the_same_as_zipped_ones(tmp_path):
    data = np.random.default_rng(0).integers(0, 200, (12, 10, 8)).astype(np.int16)
    img = nib.Nifti1Image(data, np.diag([-1, -1, 2, 1]))
    img.header.set_slope_inter(0.5, 3)
    for n in ("a.nii", "a.nii.gz"):
        nib.save(img, tmp_path / n)
    (a, sa, _), (b, sb, _) = (load_image([tmp_path / n] * 2) for n in ("a.nii", "a.nii.gz"))
    assert np.array_equal(a, b) and np.array_equal(sa, sb) and a.shape == (2, 12, 10, 8)
    assert np.array_equal(load_label(tmp_path / "a.nii"), load_label(tmp_path / "a.nii.gz"))
