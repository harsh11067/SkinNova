import numpy as np
import pandas as pd
import pytest
import torch

from ml.cv import med_head as mh


def part(d, v, g, img, split, F): np.savez(d / f"med_{v}_{g}.npz", img=np.array(img), split=np.array(split), F=np.array(F, np.float16))


def test_parts_are_joined_per_split_and_rows_follow_the_table(tmp_path):
    part(tmp_path, "id", 0, ["a", "c"], ["train", "val"], [[1, 1], [3, 3]]); part(tmp_path, "id", 1, ["b", "d"], ["train", "val"], [[2, 2], [4, 4]]); P, sha = mh.load_parts(tmp_path, "id")
    k, X = mh.rows(pd.DataFrame({"img": ["b", "a", "zz"]}), P["train"]); assert k.tolist() == [True, True, False] and X[:, 0].tolist() == [2, 1] and len(sha) == 2 and mh.load_parts(tmp_path, "h")[0] == {}


@pytest.mark.parametrize("img,F", [(["a"], [[1, 1]]), (["x"], [[np.nan, 1]])])
def test_duplicates_and_bad_numbers_are_errors(tmp_path, img, F):
    part(tmp_path, "id", 0, ["a"], ["train"], [[1, 1]]); part(tmp_path, "id", 1, img, ["train"], F)
    with pytest.raises(AssertionError): mh.load_parts(tmp_path, "id")


def test_head_learns_a_separable_problem_and_l2_shrinks_it():
    rng = np.random.default_rng(0); y = np.repeat([0, 1, 2], 60); X = torch.tensor(np.eye(3)[y] * 4 + rng.normal(size=(180, 3)), dtype=torch.float32); Y = torch.tensor(y); w = torch.ones(180); W, b = mh.fit(X, Y, w, 3, 1e-4); assert float(((X @ W + b).argmax(1) == Y).float().mean()) > .95
    assert mh.fit(X, Y, w, 3, 1.0)[0].norm() < W.norm() and torch.equal(mh.fit(X, Y, w, 3, 1e-4)[0], W)


def test_photos_medsiglip_was_trained_on_never_choose_settings(): assert mh.SEEN == {"scin", "pad_ufes20"}
