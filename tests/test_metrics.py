import numpy as np
import pytest

from tumorseg.metrics import HD_MISS, dice, hd95, region_metrics


def test_metrics_match_hand_worked_values():
    a, b = np.zeros((20, 20, 20), bool), np.zeros((20, 20, 20), bool)
    a[5:10, 5:10, 5:10] = b[7:12, 5:10, 5:10] = True
    assert dice(a, b) == pytest.approx(0.6)
    assert hd95(a, b, (1, 1, 1)) == pytest.approx(2.0)
    assert hd95(a, b, (3, 1, 1)) == pytest.approx(6.0)
    none = np.zeros_like(a)
    assert dice(none, none) == 1 and dice(none, a) == 0 and hd95(none, a, (1, 1, 1)) == HD_MISS
    # Missing the whole tumour still scores 98% voxel accuracy.
    m = region_metrics(none, a, (1, 1, 1))
    assert m["dice"] == 0 and m["voxel_accuracy"] > 0.98
