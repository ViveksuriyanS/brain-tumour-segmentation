from pathlib import Path

import pytest

from tumorseg.config import load_config
from tumorseg.data import synthetic

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def brats(tmp_path_factory):
    d = tmp_path_factory.mktemp("brats")
    synthetic.make_brats(d, n=8, size=40)
    return d


@pytest.fixture
def cfg():
    c = load_config(ROOT / "configs/demo.yaml")
    c.update(patch=[32, 32, 32], base_width=4, iterations=4, val_every=2, workers=0)
    return c
