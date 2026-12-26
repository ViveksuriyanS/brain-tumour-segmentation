import numpy as np
import torch

from tumorseg.engine.inference import merge, sliding_window


def test_sliding_window_reassembles_the_scan():
    class Identity(torch.nn.Module):
        def forward(self, x):
            return torch.logit(x)

    for shape in [(50, 37, 61), (20, 40, 33)]:
        x = torch.rand(2, *shape) * 0.9 + 0.05
        assert torch.allclose(sliding_window(Identity(), x, [32, 32, 32], "cpu", tta=True), x, atol=1e-4)


def test_regions_convert_to_labels(cfg):
    lab = np.array([0, 1, 2, 4])[:, None, None]
    masks = np.stack([np.isin(lab, v) for v in cfg["regions"].values()])
    assert np.array_equal(merge(masks, cfg), lab)
