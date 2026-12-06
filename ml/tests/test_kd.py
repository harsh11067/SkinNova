import numpy as np
import pytest
import torch
import torch.nn.functional as F

from ml.cv import kd

C = ["a", "b", "c"]
G = torch.tensor([[1., 0], [1, 0], [0, 1]])


def npz(p, L, im=("x", "y"), classes=C): np.savez(p, classes=np.array(classes), img_train=np.array(im), L_train=np.array(L, np.float16)); return p


L1, L2 = [[4, 0, 0], [0, 3, 1]], [[0, 4, 0], [0, 0, 5]]


def test_targets_follow_the_photo_order_and_average_probabilities(tmp_path):
    a, b = npz(tmp_path / "a.npz", L1), npz(tmp_path / "b.npz", L2[::-1], im=("y", "x")); q = kd.targets([a, b], C, ["y", "x"], "train")
    assert np.allclose(q, (kd.soft(L1) + kd.soft(L2))[::-1] / 2, atol=1e-6) and np.allclose(q.sum(1), 1, atol=1e-6)


@pytest.mark.parametrize("kw", [dict(im=("x", "z")), dict(classes=["a", "c", "b"]), dict(im=("x", "x")), dict(L=[[np.nan, 0, 0], [0, 0, 0]]), dict(L=[[1, 2], [1, 2]])])
def test_bad_teacher_files_are_errors_never_filled_in(tmp_path, kw):
    f = npz(tmp_path / "a.npz", kw.pop("L", L1), **kw)
    with pytest.raises(ValueError): kd.targets([f], C, ["x", "y"], "train")


def test_missing_split_is_an_error(tmp_path):
    with pytest.raises(KeyError): kd.targets([npz(tmp_path / "a.npz", L1)], C, ["x"], "unlabelled")


def test_labelled_loss_equals_the_formula_written_out():
    o = torch.randn(5, 3); y = F.one_hot(torch.tensor([0, 1, 2, 0, 1]), 3).float(); q = torch.softmax(torch.randn(5, 3) / 2, 1); ys = .95 * y + .05 / 3; lp = o.log_softmax(1)
    hard = -(ys * lp).sum(1).mean() + .3 * -((ys @ G) * torch.log(lp.exp() @ G)).sum(1).mean(); k = 4 * F.kl_div((o / 2).log_softmax(1), q, reduction="batchmean")
    assert torch.allclose(kd.loss(o, y, q, G, .7), .3 * hard + .7 * k)


def test_unlabelled_photo_gets_no_invented_label():
    o = torch.randn(4, 3); q = torch.softmax(torch.randn(4, 3) / 2, 1); k = 4 * F.kl_div((o / 2).log_softmax(1), q, reduction="batchmean")
    assert torch.allclose(kd.loss(o, torch.zeros(4, 3), q, G, .7), .7 * k)
    match = torch.log(q) * 2; assert kd.loss(match, torch.zeros(4, 3), q, G, .7).abs() < 1e-5


def test_photo_weight_multiplies_only_its_own_loss_and_ones_change_nothing():
    torch.manual_seed(1); o = torch.randn(4, 3); y = F.one_hot(torch.tensor([0, 1, 2, 2]), 3).float(); q = torch.softmax(torch.randn(4, 3) / 2, 1)
    base = kd.loss(o, y, q, G, .7); assert torch.allclose(kd.loss(o, y, q, G, .7, sw=torch.ones(4)), base)
    w = torch.tensor([1., 1., 1., 2.]); per = [kd.loss(o[i:i + 1], y[i:i + 1], q[i:i + 1], G, .7) for i in range(4)]
    assert torch.allclose(kd.loss(o, y, q, G, .7, sw=w), (per[0] + per[1] + per[2] + 2 * per[3]) / 4, atol=1e-6)
