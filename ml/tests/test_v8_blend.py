import numpy as np
import pytest

from ml.eval.v8_blend import choose, mix


def test_mix_keeps_rows_summing_to_one():
    a = np.array([[0.7, 0.2, 0.1], [0.1, 0.1, 0.8]]); b = np.array([[0.1, 0.8, 0.1], [0.3, 0.3, 0.4]])
    q = mix(a, b, 0.3)
    assert np.allclose(q.sum(1), 1.0) and np.allclose(q[0], [0.52, 0.38, 0.1])
    with pytest.raises(ValueError):
        mix(a, b[:1], 0.3)


def test_choose_prefers_the_smaller_weight_on_ties():
    assert choose({0.1: 0.80, 0.2: 0.80, 0.3: 0.79}) == 0.1
    assert choose({0.1: 0.78, 0.2: 0.81}) == 0.2
