from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
import torch

from tumorseg.config import load_config
from tumorseg.data import synthetic
from tumorseg.data.arrange import arrange
from tumorseg.data.cases import find_cases, make_splits
from tumorseg.data.preprocessing import prepare
from tumorseg.engine.evaluator import evaluate, evaluate_external
from tumorseg.engine.trainer import train

ROOT = Path(__file__).resolve().parents[1]


def _mu(root, tmp, patients):
    """Synthetic scans under the names MU-Glioma-Post uses, with a surgical cavity in each."""
    synthetic.make_brats(tmp, n=patients * 2, size=40, new_names=True)
    for i, seg in enumerate(sorted(Path(tmp).rglob("*-seg.nii.gz"))):
        d = root / f"PatientID_{i // 2 + 1:04d}" / f"Timepoint_{i % 2 + 1}"
        d.mkdir(parents=True)
        pre = f"{d.parent.name}_{d.name}_"
        for new, old in dict(brain_t1n="t1n", brain_t1c="t1c", brain_t2w="t2w", brain_t2f="t2f").items():
            nib.save(nib.load(str(seg).replace("-seg", f"-{old}")), d / f"{pre}{new}.nii")
        img = nib.load(seg)
        lab = np.asarray(img.dataobj).astype(np.uint8)
        lab[18:22, 18:22, 18:22] = 4
        nib.save(nib.Nifti1Image(lab, img.affine), d / f"{pre}tumorMask.nii")


def test_after_treatment_model_starts_from_2021_and_both_are_scored_on_the_same_scans(brats, cfg, tmp_path):
    prepare(brats, tmp_path / "w", cfg)
    train(tmp_path / "w", cfg, tmp_path / "o")
    _mu(tmp_path / "mu", tmp_path / "raw", 6)
    (tmp_path / "mu/PatientID_0001/Timepoint_1/PatientID_0001_Timepoint_1_brain_t2w.nii").unlink()
    data = arrange(tmp_path / "mu", tmp_path / "data", "mu-glioma-post")
    c = load_config(ROOT / "configs/mu_glioma_post.yaml")
    c.update({k: cfg[k] for k in ("patch", "base_width", "workers")}, iterations=1, val_every=1)
    cases = find_cases(data, c)
    assert len(cases) == 11 and cases[0]["id"] == "MU-0001-2"  # the scan with a missing file is skipped
    patients = [{i.rsplit("-", 1)[0] for i in ids} for ids in make_splits(cases, c).values()]
    assert sum(map(len, patients)) == len(set.union(*patients)) == 6

    prepare(data, tmp_path / "w2", c)
    c.update(lr=0.0, weight_decay=0.0)
    train(tmp_path / "w2", c, tmp_path / "o2", init=tmp_path / "o/best.pt")
    a, b = (torch.load(tmp_path / p, weights_only=True)["model"] for p in ("o/best.pt", "o2/best.pt"))
    for k in a:  # WT, TC, ET outputs are kept; the cavity output is new
        assert torch.equal(a[k], b[k][:3] if k.startswith("heads.") else b[k])
    after = evaluate(tmp_path / "w2", tmp_path / "o2/best.pt", tmp_path / "t2", tta=False, figures=0)
    before = evaluate_external(
        data, c, tmp_path / "o/best.pt", tmp_path / "t1", tta=False, figures=0, work=tmp_path / "w2"
    )
    assert list(after.index) == ["WT", "TC", "ET", "RC"] and list(before.index) == ["WT", "TC", "ET"]
    assert after["cases"].iloc[0] == before["cases"].iloc[0] == 2
    with pytest.raises(ValueError, match="regions this config lacks"):
        train(tmp_path / "w", cfg, tmp_path / "o3", init=tmp_path / "o2/best.pt")


def test_utsw_uses_only_hand_corrected_masks_with_defined_labels(tmp_path, capsys):
    synthetic.make_brats(tmp_path / "raw", n=3, size=40)
    for i, seg in enumerate(sorted((tmp_path / "raw").rglob("*_seg.nii.gz"))):
        d = tmp_path / "ut" / f"BT{i + 1:04d}"
        d.mkdir(parents=True)
        for c in ("t1", "t1ce", "t2", "flair"):
            nib.save(nib.load(str(seg).replace("_seg", f"_{c}")), d / f"brain_{c}.nii")
        nib.save(nib.load(seg), d / "tumorseg_FeTS.nii")
        if i == 0:
            nib.save(nib.load(seg), d / "rtumorseg_manual_correction.nii")
            nib.save(nib.load(seg), d / "tumorseg_manual_correction.nii")
        if i == 2:
            img = nib.load(seg)
            lab = np.asarray(img.dataobj).astype(np.uint8)
            lab[0, 0, 0] = 3
            nib.save(nib.Nifti1Image(lab, img.affine), d / "rtumorseg_manual_correction.nii")
    data = arrange(tmp_path / "ut", tmp_path / "data", "utsw-glioma")
    assert "1 scans ready" in (said := capsys.readouterr().out) and "1 left out" in said
    found = find_cases(data, load_config(ROOT / "configs/utsw_glioma.yaml"))
    assert [c["id"] for c in found] == ["UTSW-0001"]
    assert Path(found[0]["label"]).resolve().name == "rtumorseg_manual_correction.nii"
