"""NaSch シミュレータと車列順の速度相関（ex05_NaSch/exp_design.md §1 P1 追加）のテスト。"""

import numpy as np
import pytest

from rsmi.nasch import simulate
from rsmi.nasch_coupling import (RunSums, block_sums, deviation, lag_sums, null_max, ridge,
                                 shuffle_within_time)


@pytest.mark.parametrize("rho", [0.1, 0.3])
def test_p0_deterministic_flow(rho):
    L = 120
    N = int(rho * L)
    tr = simulate(L, N, ["jam", "homog"], v_max=5, p=0.0, burn=600, steps=50,
                  rng=np.random.default_rng(0))
    assert np.allclose(tr.flow[:, -50:], min(5 * rho, 1 - rho))


def test_vmax1_flow_matches_exact():
    L, rho, p = 400, 0.3, 0.25
    tr = simulate(L, int(rho * L), ["jam"] * 8, v_max=1, p=p, burn=1000, steps=2000,
                  rng=np.random.default_rng(1))
    q = 1 - p
    exact = 0.5 * (1 - np.sqrt(1 - 4 * q * rho * (1 - rho)))
    assert abs(tr.flow[:, 1000:].mean() - exact) < 0.005


def test_lag_sums_match_direct():
    rng = np.random.default_rng(2)
    u = deviation(rng.integers(0, 6, size=(2, 30, 7)))
    S = lag_sums(u, tau_max=5)
    for tau in (0, 3, 5):
        for r in (-2, 0, 3):
            direct = sum((u[:, t] * np.roll(u[:, t + tau], -r, axis=1)).sum(1)
                         for t in range(30 - tau))
            assert np.allclose(S[:, tau, r % 7], direct)


def test_block_ratio_is_one_without_car_order():
    rng = np.random.default_rng(3)
    v = rng.integers(0, 6, size=(1, 1, 20)).repeat(20000, axis=1)
    u = deviation(shuffle_within_time(v, rng))
    num, den = block_sums(u, 8)
    assert abs(num[0] / den[0] - 1) < 0.03


def test_backward_ridge_detected_and_shuffle_null_removes_it():
    # 低速の点が 1 台後ろへ 3 ステップごとに移る合成パターン（各車の減速は 1 ステップ）
    rng = np.random.default_rng(4)
    R, T, N = 4, 600, 40
    v = np.full((R, T, N), 5, dtype=np.int8)
    for r in range(R):
        for start in rng.choice(T - 40, size=40, replace=False):
            i0 = rng.integers(N)
            for k in range(8):
                v[r, start + 3 * k, (i0 - k) % N] = 0
    sums, u = RunSums.from_velocity(v, np.zeros(R), tau_max=32, r_max=8)
    thr = np.quantile(null_max(u, 32, 8, 20, rng), 0.95)
    st = sums.stats()
    back = ridge(st["C_map"], thr, "back")
    assert back["detected"]
    assert list(back["tau_star"][:5]) == [3, 6, 9, 12, 15]
    assert not ridge(st["C_map"], thr, "fwd")["detected"]
