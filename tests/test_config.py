import numpy as np

from tumorseg.config import plan_patch, plan_strides


def test_planning():
    p = plan_patch([140, 172, 138])
    assert np.prod(p) <= 128**3 * 1.1 and all(v % 32 == 0 for v in p)
    thin = plan_patch([512, 512, 30])
    st = plan_strides(thin, [0.8, 0.8, 5.0])
    assert st[0] == [2, 2, 1]
    assert all(d % np.prod([s[i] for s in st]) == 0 for i, d in enumerate(thin))
