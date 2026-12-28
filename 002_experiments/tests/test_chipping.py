"""物理と幾何の最小テスト（設計書 003_code_design.md §9）。"""

import numpy as np
import pytest
import torch

from rsmi.chipping import HAVE_NUMBA, advance, make_initial_state, run_trajectory, simulate_chipping
from rsmi.dataset import Geometry1D, extract_v_e_pairs_1d
from rsmi.model import CoarseGrainer, align_ordinal, ordinal_bias_init
from rsmi.training import evaluate_infonce, train_rsmi


@pytest.mark.parametrize("w", [0.0, 0.33, 1.0, 5.0])
@pytest.mark.parametrize("init", ["uniform", "condensate", "random"])
def test_mass_conservation(w, init):
    rng = np.random.default_rng(0)
    m = make_initial_state(32, 1.0, 4, init, rng)
    advance(m, w, 200 * 32, rng)
    assert np.all(m >= 0)
    assert np.all(m.sum(axis=1) == 32)


def test_w0_stationary_distribution_is_geometric():
    configs = simulate_chipping(L=64, w=0.0, rho=1.0, n_chains=64, n_burn_in=500,
                                n_samples_per_chain=20, n_thin=10, rng=np.random.default_rng(1))
    assert abs(np.mean(configs == 0) - 0.5) < 0.02
    assert abs(np.mean(configs == 1) - 0.25) < 0.02


@pytest.mark.parametrize("env_width", [None, 5])
def test_window_extraction_partitions_ring(env_width):
    L, L_V, L_B = 40, 6, 4
    geom = Geometry1D(L, L_V, L_B, env_width)
    v, b, e = (set(geom.v_offsets % L), set(geom.b_offsets % L), set(geom.e_offsets % L))
    assert not (v & b) and not (v & e) and not (b & e)
    if env_width is None:
        assert v | b | e == set(range(L))
        assert geom.n_e == L - L_V - 2 * L_B
    else:
        assert geom.n_e == 2 * env_width

    # 配位 = サイト番号なら、取り出した値から窓の位置がわかる（周期境界をまたぐ窓を含む）
    configs = np.tile(np.arange(L), (50, 1))
    V, E = extract_v_e_pairs_1d(configs, geom, n_windows=4, rng=np.random.default_rng(2))
    for v_row, e_row in zip(V.astype(int), E.astype(int)):
        start = v_row[0]
        assert np.array_equal(v_row, (start + geom.v_offsets) % L)
        assert np.array_equal(e_row, (start + geom.e_offsets) % L)
    assert np.any(V.astype(int)[:, 0] > L - L_V)  # 周期境界をまたいだ窓がある


def test_infonce_is_zero_for_independent_e():
    rng = np.random.default_rng(3)
    configs = simulate_chipping(L=64, w=0.0, rho=1.0, n_chains=64, n_burn_in=300,
                                n_samples_per_chain=40, n_thin=5, rng=rng)
    geom = Geometry1D(64, 8, 8)
    V, E = extract_v_e_pairs_1d(configs, geom, n_windows=2, rng=rng)
    E = E[rng.permutation(len(E))]  # V と独立にする
    V = torch.from_numpy(V - 1.0)
    E = torch.from_numpy((E - E.mean(0)) / (E.std(0) + 1e-6))
    n_train, n_val = len(V) * 3 // 5, len(V) // 5
    val = (V[n_train:n_train + n_val], E[n_train:n_train + n_val])
    cg, critic, _ = train_rsmi(V[:n_train], E[:n_train], 300, 200, learn_filter=False,
                               init_weights=np.ones(8), use_bias=True, init_bias=0.0,
                               lr_critic=1e-3, log_every=0, seed=0,
                               validation=val, validate_every=25)
    mean, _ = evaluate_infonce(cg, critic, V[n_train + n_val:], E[n_train + n_val:], 200)
    assert abs(mean) < 0.02


@pytest.mark.parametrize("form", ["quadratic", "free"])
def test_ordinal_h_with_uniform_filter_is_total_mass(form):
    # λ = κ·1 と二次のオフセットなら h は平均 Σm・幅 1/√κ の離散ガウス → κ が大きいと h = Σm
    L_V, M, kappa = 4, 30, 50.0
    masses = torch.tensor([[0, 0, 0, 0], [1, 1, 1, 1], [3, 0, 2, 1], [9, 0, 0, 12]],
                          dtype=torch.float32)
    cg = CoarseGrainer(L_V, kappa * np.ones(L_V), n_levels=M + 1, level_offset=L_V, level_scale=2.0,
                       init_bias=ordinal_bias_init(M + 1, L_V, kappa, form), ordinal_form=form)
    v = masses - 1.0  # (m − ρ)/ρ
    expected = (masses.sum(1) - L_V) / 2.0
    assert torch.equal(cg.sample_hard(v)[:, 0], expected)
    assert torch.allclose(cg.sample_relaxed(v, 0.1)[:, 0], expected, atol=1e-3)
    assert torch.allclose(cg.expected_level(v), masses.sum(1), atol=1e-3)
    # 総質量が上限 M を超える（v = 9 → m = 10、Σm = 40 > M = 30）と h は M に張り付く
    assert cg.expected_level(torch.full((1, L_V), 9.0)).item() == pytest.approx(M, abs=1e-3)


@pytest.mark.parametrize("form", ["quadratic", "free"])
def test_align_ordinal_mirrors_distribution(form):
    torch.manual_seed(0)
    n_levels, weights = 7, -np.array([0.5, 0.3, 0.8])
    bias = (np.array([1.3, np.log(0.4)]) if form == "quadratic"
            else np.random.default_rng(0).normal(size=n_levels))
    aligned_w, aligned_b = align_ordinal(weights, bias, n_levels, form)
    assert aligned_w.sum() > 0
    v = torch.randn(5, 3)
    probs = [torch.softmax(CoarseGrainer(3, w, init_bias=b, n_levels=n_levels,
                                         ordinal_form=form).logits(v), dim=1)
             for w, b in ((weights, bias), (aligned_w, aligned_b))]
    assert torch.allclose(probs[1], probs[0].flip(1), atol=1e-5)


def test_single_attempt_update_rule_and_trajectory_conservation():
    L, rng = 12, np.random.default_rng(4)
    m = make_initial_state(L, 2.0, 1, "random", rng)
    seen = set()
    for _ in range(2000):
        before = m[0].copy()
        advance(m, 1.0, 1, rng)
        diff = m[0] - before
        changed = np.flatnonzero(diff)
        if len(changed) == 0:
            continue
        assert len(changed) == 2
        source = changed[diff[changed] < 0][0]
        target = changed[diff[changed] > 0][0]
        assert (target - source) % L in (1, L - 1)
        amount = diff[target]
        assert diff[source] == -amount
        assert amount == 1 or amount == before[source]
        seen.add("chip" if amount == 1 and before[source] > 1 else
                 "aggregate" if amount > 1 else "single")
    assert {"chip", "aggregate"} <= seen

    m0 = make_initial_state(16, 1.0, 3, "uniform", rng)
    traj = run_trajectory(m0, np.array([0.1, 1.0, 5.0]), np.array([0, 1, 5, 50]), rng)
    assert traj.shape == (4, 3, 16)
    assert np.all(traj.sum(axis=2) == 16)
    assert np.array_equal(traj[0], m0)


@pytest.mark.skipif(not HAVE_NUMBA, reason="numba is not installed")
def test_numba_and_numpy_kernels_agree():
    m0 = make_initial_state(16, 1.0, 3, "random", np.random.default_rng(5))
    a, b = m0.copy(), m0.copy()
    advance(a, np.array([0.0, 0.5, 3.0]), 3000, np.random.default_rng(6), use_numba=True)
    advance(b, np.array([0.0, 0.5, 3.0]), 3000, np.random.default_rng(6), use_numba=False)
    assert np.array_equal(a, b)
