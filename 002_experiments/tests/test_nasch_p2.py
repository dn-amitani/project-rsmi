import importlib
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def p2(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "ex05_NaSch"))
    return importlib.import_module("005_2_car_pair_rsmi")


@pytest.mark.parametrize("b", [0, 1, 2])
def test_windows_skip_b_cars_at_each_end_of_wrapped_pair(p2, b):
    v = np.arange(3 * 32).reshape(1, 3, 32)
    runs, t, i = (np.array([n]) for n in (0, 0, 31))
    pair, env = p2.windows(v, runs, t, i, 2, b)
    assert pair.item() == 6 * 31  # front car wraps to car zero
    np.testing.assert_array_equal(env[0, :8], 64 + np.arange(30-b, 22-b, -1))
    np.testing.assert_array_equal(env[0, 8:], 64 + np.arange(1+b, 9+b))


def test_candidates_are_distinct_runs_from_same_init(p2, monkeypatch):
    rng = np.random.default_rng(72)
    init = np.array(["jam", "homog"] * 32)
    pools = p2.split_runs(init, True, rng)
    groups = [a for pool in pools.values() for a in pool.values()]
    assert len(np.unique(np.concatenate(groups))) == sum(map(len, groups)) == 64
    windows = p2.windows

    def checked(v, runs, *args):
        assert np.all(init[runs] == init[runs[:, :1]])
        assert np.all(np.diff(np.sort(runs, axis=1), axis=1) > 0)
        if target is not None:
            assert np.all(runs[:, 0] == target)
            assert np.isin(runs[:, 1:], pools["jam"]["ref"]).all()
        return windows(v, runs, *args)

    monkeypatch.setattr(p2, "windows", checked)
    v = np.zeros((64, 12, 32), dtype=np.int8)
    for split, target in (("train", None), ("val", None), ("test", pools["jam"]["test"][0])):
        p2.batch(v, pools, split, rng, 64, 10, 2, target=target)
