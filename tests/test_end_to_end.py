import nibabel as nib
import torch

from tumorseg.config import auto_config, load_config
from tumorseg.data import synthetic
from tumorseg.data.cases import find_cases
from tumorseg.data.preprocessing import prepare
from tumorseg.engine.inference import load_model, predict_case
from tumorseg.engine.trainer import train


def test_train_resumes_and_test_cases_stay_out_of_cache(brats, tmp_path, cfg):
    s = prepare(brats, tmp_path / "w", cfg)
    assert not any((tmp_path / "w/cache" / f"{i}.npz").exists() for i in s["test"])
    train(tmp_path / "w", cfg, tmp_path / "o", max_hours=1e-9)
    assert torch.load(tmp_path / "o/last.pt", weights_only=True)["step"] == 1
    train(tmp_path / "w", cfg, tmp_path / "o")
    assert torch.load(tmp_path / "o/last.pt", weights_only=True)["step"] == 4


def test_new_ct_dataset_runs_from_auto_config(tmp_path):
    synthetic.make_ct(tmp_path / "ct", n=6)
    auto_config(tmp_path / "ct", tmp_path / "c.yaml")
    c = load_config(tmp_path / "c.yaml")
    assert c["normalise"] == "ct" and c["regions"] == {"organ_incl_tumour": [1, 2], "cancer": [2]}
    c.update(base_width=4, iterations=2, val_every=2, workers=0)
    prepare(tmp_path / "ct", tmp_path / "w", c)
    train(tmp_path / "w", c, tmp_path / "o")
    case = find_cases(tmp_path / "ct", c)[0]
    lab, *_ = predict_case(*load_model(tmp_path / "o/best.pt"), case["images"])
    assert lab.shape == nib.load(case["label"]).shape
