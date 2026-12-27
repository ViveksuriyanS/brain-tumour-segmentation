from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from tumorseg.config import load_config
from tumorseg.data import synthetic
from tumorseg.data.cases import find_cases, make_splits
from tumorseg.data.io import load_image
from tumorseg.data.preprocessing import prepare
from tumorseg.engine import evaluator
from tumorseg.engine.trainer import train
from tumorseg.report import write_report

ROOT = Path(__file__).resolve().parents[1]


def test_model_trained_on_2021_scores_newer_files(brats, cfg, tmp_path, monkeypatch):
    prepare(brats, tmp_path / "w", cfg)
    train(tmp_path / "w", cfg, tmp_path / "o")
    synthetic.make_brats(tmp_path / "new", n=2, size=40, new_names=True)
    new = load_config(ROOT / "configs/brats2023.yaml")

    # Stand in for a perfect model that answers with 2021 label numbers (enhancing tumour = 4).
    def perfect(model, cfg, stats, dev, paths, tta):
        img, spacing, ref = load_image(paths)
        lab = np.asarray(nib.as_closest_canonical(nib.load(paths[0].replace("-t1n", "-seg"))).dataobj)
        return np.where(lab == 3, 4, lab).astype(np.uint8), img, spacing, ref

    monkeypatch.setattr(evaluator, "predict_case", perfect)
    s = evaluator.evaluate_external(tmp_path / "new", new, tmp_path / "o/best.pt", tmp_path / "ext")
    assert s["dice"].tolist() == [1, 1, 1] and s["cases"].tolist() == [2, 2, 2]
    write_report({"BraTS-Africa": tmp_path / "ext/summary.csv"}, tmp_path / "results.md")
    text = (tmp_path / "results.md").read_text(encoding="utf-8")
    assert "## BraTS-Africa (2 test scans)" in text and "| ET | 1.000 |" in text


def test_mismatched_dataset_is_refused(brats, cfg, tmp_path):
    prepare(brats, tmp_path / "w", cfg)
    train(tmp_path / "w", cfg, tmp_path / "o")
    cfg["regions"] = {"WT": [1, 2, 4]}
    with pytest.raises(ValueError, match="does not match the model"):
        evaluator.evaluate_external(brats, cfg, tmp_path / "o/best.pt", tmp_path / "ext")


@pytest.mark.parametrize("name", ["brats2023", "brats2024_post_treatment"])
def test_repeat_scans_of_a_patient_stay_together(name):
    c = load_config(ROOT / f"configs/{name}.yaml")
    cases = [dict(id=f"BraTS-GLI-{p:05d}-{s:03d}") for p in range(20) for s in (100, 101)]
    parts = [{i[:15] for i in ids} for ids in make_splits(cases, c).values()]
    assert sum(len(p) for p in parts) == 20 and len(set.union(*parts)) == 20


def test_new_file_names_are_found(tmp_path):
    synthetic.make_brats(tmp_path, n=2, size=40, new_names=True)
    found = find_cases(tmp_path, load_config(ROOT / "configs/brats2023.yaml"))
    assert [c["id"] for c in found] == ["BraTS-SSA-00000-000", "BraTS-SSA-00001-000"]
    assert all(len(c["images"]) == 4 for c in found)


def test_unzipped_files_are_found(tmp_path):
    synthetic.make_brats(tmp_path, n=2, size=40, new_names=True)
    for f in list(tmp_path.rglob("*.nii.gz")):
        nib.save(nib.load(f), f.with_suffix(""))
        f.unlink()
    found = find_cases(tmp_path, load_config(ROOT / "configs/brats2023.yaml"))
    assert len(found) == 2 and all(Path(p).exists() for c in found for p in c["images"])
