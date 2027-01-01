import importlib
from pathlib import Path

import numpy as np
import pytest
import torch


@pytest.fixture
def fields(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "ex05_NaSch"))
    return importlib.import_module("nasch_p4_fields")


def test_spatial_environment_skips_two_cars_at_each_end(fields):
    v = np.broadcast_to(np.arange(70), (4, 24, 70))
    r = np.arange(4)[None]
    for w in (2, 8, 32):
        x, y = fields.p4.gather(v, (r, 0*r, 0*r+69), w, "space")
        np.testing.assert_array_equal(x[0], (69+np.arange(w)) % 70)
        np.testing.assert_array_equal(y[0,0], np.r_[59:67, w+1:w+9])


def test_low_stretches_and_empty_iou(fields):
    raw = np.array([[0,1,5,5,0,5,1], [0]*7, [5]*7, [5,1,1,5,0,5,5]])
    hist = fields.lengths(raw)
    np.testing.assert_array_equal(hist, [0,2,1,1,0,0,0,1])
    image = fields.spread(np.array([[4.,5.]]), 7, 3)
    assert np.isnan(image[0,6])
    score, union = fields.iou(np.array([[5]*6+[0]]), image)
    assert np.isnan(score) and union == 0


def test_nce_contrasts_joint_environment_once(fields):
    weight = torch.zeros(1,6,2,6)
    weight[0,0,:,0] = 1
    y = torch.tensor([[[0,0],[0,1],[1,0],[1,1]]])
    bound = fields.p4.joint_nce(weight, torch.zeros((1,1), dtype=torch.long), y)
    assert bound.item() == pytest.approx(np.log(4)+2-np.log(np.exp(2)+2*np.e+1))


def test_test_negatives_are_three_separate_reference_runs_in_target_branch(fields):
    pools = {"jam": {"test":[0], "ref":[1,2,3,4]}, "homog": {"test":[5], "ref":[6,7,8,9]}}
    runs, t, _ = fields.p4.windows(pools,"test",64,(10,256,70),17,5)
    assert (runs[:,0] == 5).all()
    assert np.isin(runs[:,1:], pools["homog"]["ref"]).all()
    assert (np.diff(np.sort(runs[:,1:],axis=1),axis=1)>0).all()
    assert t.min() >= 10 and t.max()+10 < 256


def test_wave_recovers_backward_translation_with_a_missing_tail(fields):
    rng = np.random.default_rng(72)
    row = rng.integers(0, 6, size=70)
    image = np.stack([np.roll(row, -t) for t in range(256)]).astype(float)
    image[:, -6:] = np.nan
    assert fields.wave(image) == pytest.approx(-1.)
    assert np.isnan(fields.wave(np.ones_like(image)))
