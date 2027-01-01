import importlib
from pathlib import Path

import numpy as np
import pytest
import torch


@pytest.fixture
def p3(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "ex05_NaSch"))
    return importlib.import_module("005_3_multiscale")


def test_forecasts_are_anchored_to_rear_across_ring_seam(p3):
    v = np.arange(4*12*16).reshape(4, 12, 16)
    runs = np.arange(4)[None]
    i = np.array([[14, 0, 3, 1]])
    x, y = p3.gather(v, runs, np.zeros_like(runs), i)
    np.testing.assert_array_equal(x[0], [14, 15, 0, 1, 2, 3, 4, 5])
    for r in range(4):
        np.testing.assert_array_equal(y[0, r], v[r, [1, 5, 10], (i[0, r]-np.array([1, 4, 8])) % 16])


def test_conditional_gain_only_for_extra_information(p3):
    rear = torch.arange(6).repeat_interleave(6)
    front = torch.arange(6).repeat(6)
    h = torch.stack((rear, front), dim=1).repeat(40, 1)
    y = torch.stack((front, rear, front), dim=1).repeat(40, 1)
    g = p3.gains(h, y, *p3.conditional_tables(h, y))
    assert torch.all(g[0] == 0)
    assert g[1, 0] > 1.5 and g[1, 2] > 1.5
    assert g[1, 1] <= 0


def test_full_ring_snapshots_preserve_child_order_and_mask_tails(p3):
    raw = (np.arange(70)[None, :] % 6).repeat(4, axis=0)
    layers = [p3.Encoder(2) for _ in range(3)]
    for layer in layers:
        with torch.no_grad():
            # Deterministically pick the *front* child at each level.
            layer.net.weight.fill_(-1000)
            layer.net.weight[torch.arange(36), torch.arange(36) % 6] = 1000
    x = torch.arange(6).repeat(8, 1).T
    h = x[:, :4]
    images, data = p3.snapshots(raw, layers, x, h, 123)
    for w, im in zip(p3.WIDTHS, images[1:]):
        labels = raw[:, w-1::w]
        np.testing.assert_array_equal(data[f"labels{w}"], labels)
        np.testing.assert_array_equal(im[:, :labels.shape[1]*w], np.repeat(labels, w, axis=1))
        assert np.isnan(im[:, labels.shape[1]*w:]).all()
