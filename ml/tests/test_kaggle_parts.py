"""V7-FINAL: Kaggle prediction parts join into whole sets in split order, or not at all."""
import numpy as np
import pytest

from ml.eval import kaggle_parts as kp

SPLIT = {"val": [f"v{i}" for i in range(10)], "india_val": ["a", "b", "c"]}


def part(s, a, b, seed=0):
    im = SPLIT[s][a:b]; return {f"img_{s}": np.array(im), f"P_{s}": np.random.default_rng(seed + a).dirichlet(np.ones(4), len(im)).astype(np.float32), f"start_{s}": np.array(a)}


def test_halves_join_in_any_order_and_whole_sets_pass():
    p1, p2, p3 = part("val", 0, 6), part("val", 6, None), part("india_val", 0, None)
    o = kp.merge([p2, p3, p1], SPLIT)
    assert o["img_val"].tolist() == SPLIT["val"] and np.allclose(o["P_val"], np.vstack([p1["P_val"], p2["P_val"]])) and o["img_india_val"].tolist() == SPLIT["india_val"]


@pytest.mark.parametrize("parts", [[(0, 6), (7, None)], [(0, 6), (5, None)], [(0, 6)], [(2, None)]])
def test_gap_overlap_or_missing_rows_are_refused(parts):
    with pytest.raises(ValueError): kp.merge([part("val", a, b) for a, b in parts], SPLIT)


def test_wrong_order_is_refused():
    p = part("india_val", 0, None); p["img_india_val"] = p["img_india_val"][::-1]
    with pytest.raises(ValueError): kp.merge([p], SPLIT)


def test_compare_matches_rows_by_name():
    k = part("val", 0, None); P = k["P_val"].copy(); loc_img = k["img_val"][:4][::-1]; loc_P = P[:4][::-1] + 1e-4
    r = kp.compare(k["img_val"], k["P_val"], loc_img, loc_P)
    assert r["n"] == 4 and r["top1_same"] == 4 and r["max_abs_dp"] == pytest.approx(1e-4, abs=1e-6)
