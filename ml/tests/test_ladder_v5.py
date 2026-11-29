import numpy as np
import pandas as pd

from ml.cv.ladder_v5 import lesion

CL = ["tinea", "benign_lesion", "suspicious_lesion"]


def fr(n=200): return pd.DataFrame({"y": ["suspicious_lesion", "benign_lesion"] * (n // 2)}), np.arange(n).astype(str)


def test_perfect_random_and_inverted():
    d, c = fr(); s = np.where(d.y == "suspicious_lesion", .8, .1); p = np.c_[np.full(200, .1), .9 - s, s]; assert lesion(d, p, CL, c)["auroc"] == 1 and lesion(d, np.c_[p[:, 0], p[:, 2], p[:, 1]], CL, c)["auroc"] == 0
    q = np.full((200, 3), 1 / 3); assert lesion(d, q, CL, c)["auroc"] == .5


def test_a_rash_answer_does_not_blur_it_and_small_sets_are_refused():
    d, c = fr(); s = np.where(d.y == "suspicious_lesion", .03, .01); p = np.c_[.96 * np.ones(200), .04 - s, s]; r = lesion(d, p, CL, c); assert r["auroc"] == 1 and r["flagged_p15_malignant"] == 0
    assert lesion(d[:12], p[:12], CL, c[:12]) is None


def test_rows_that_are_not_growths_are_ignored():
    d, c = fr(); e = pd.concat([d, pd.DataFrame({"y": ["tinea"] * 50})], ignore_index=True); p = np.tile([.2, .3, .5], (250, 1)); assert lesion(e, p, CL, np.arange(250).astype(str))["n_malignant"] == 100
