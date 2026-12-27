from pathlib import Path

import pandas as pd
import torch

from tumorseg.config import load_config
from tumorseg.data import synthetic
from tumorseg.data.cases import find_cases
from tumorseg.data.preprocessing import prepare
from tumorseg.engine.crossval import cross_validate, make_folds
from tumorseg.engine.trainer import train

ROOT = Path(__file__).resolve().parents[1]


def test_every_patient_is_tested_once_by_a_model_that_never_saw_them(brats, cfg, tmp_path):
    prepare(brats, tmp_path / "w", cfg)
    train(tmp_path / "w", cfg, tmp_path / "o")
    for g, n in (("glioma", 6), ("other", 4)):
        synthetic.make_brats(tmp_path / "raw" / g, n=n, size=40, seed=n, new_names=True)
    for f in sorted((tmp_path / "raw/other").rglob("*.nii.gz")):  # give the second group its own IDs
        new = tmp_path / "raw/other" / f.parent.name.replace("-000", "-001").replace("SSA-0", "SSA-9")
        new.mkdir(exist_ok=True)
        f.rename(new / f.name.replace(f.parent.name, new.name))
    new_cfg = load_config(ROOT / "configs/brats_africa_finetune.yaml")
    new_cfg.update({k: cfg[k] for k in ("patch", "base_width", "workers")}, iterations=2, val_every=1)
    folds = make_folds(find_cases(tmp_path / "raw", new_cfg), new_cfg, 2)
    for s in folds:
        assert not set(s["test"]) & (set(s["train"]) | set(s["val"])) and not set(s["train"]) & set(s["val"])
        assert sum("SSA-9" in i for i in s["test"]) == 2  # both groups are spread evenly
    out = cross_validate(
        tmp_path / "raw", new_cfg, tmp_path / "o/best.pt", tmp_path / "cw", tmp_path / "co", 2
    )
    df = pd.read_csv(tmp_path / "co/per_case.csv")
    assert df["case"].nunique() == 10 and len(df) == 30
    assert out["glioma"]["cases"].iloc[0] == 6 and out["other"]["cases"].iloc[0] == 4


def test_finetuning_starts_from_the_given_weights(brats, cfg, tmp_path, capsys):
    prepare(brats, tmp_path / "w", cfg)
    train(tmp_path / "w", cfg, tmp_path / "o")
    frozen = {**cfg, "lr": 0.0, "weight_decay": 0.0, "iterations": 1, "val_every": 1}
    train(tmp_path / "w", frozen, tmp_path / "f", init=tmp_path / "o/best.pt")
    a, b = (torch.load(tmp_path / p, weights_only=True)["model"] for p in ("o/best.pt", "f/best.pt"))
    assert "Starting from the weights" in capsys.readouterr().out
    assert all(torch.equal(a[k], b[k]) for k in a)
