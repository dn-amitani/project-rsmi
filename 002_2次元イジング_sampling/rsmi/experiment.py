"""STEP 1〜4 の処理。各 STEP はログを表示しながら結果を返す。"""

from __future__ import annotations

import math

import numpy as np
import torch

from .config import BETA_C, LOG2, Settings
from .dataset import WindowGeometry, extract_v_e_pairs
from .ising import generate_configs
from .model import align_sign
from .rg import estimate_coupling, mean_abs_magnetization, nearest_neighbor_correlation, run_rg_flow
from .training import evaluate_infonce, train_rsmi


def step1_sample_and_make_dataset(settings: Settings, geom: WindowGeometry, rng: np.random.Generator):
    """STEP 1：T = Tc で配位をサンプリングし、(v, e) の学習データ・テストデータを作る。"""
    print("\n[1] Monte Carlo sampling (Swendsen-Wang cluster update) at T = Tc")
    # モンテカルロで配位を生成
    # configs = サンプリングで得られた配位の集合 (n_configs × lattice_size × lattice_size)
    configs = generate_configs(
        settings.lattice_size, BETA_C, settings.n_configs,
        settings.n_burn_in, settings.n_thin, rng,
    ) 
    print(f"    <|m|> = {mean_abs_magnetization(configs):.3f},  "
          f"<s_i s_i+1> = {nearest_neighbor_correlation(configs):.3f}  "
          f"(exact infinite-L NN corr at Tc: 0.7071)")

    V, E = extract_v_e_pairs(configs, geom, settings.n_windows, rng)

    # 先頭 20% をテスト用、残りを学習用にする
    n_test = len(V) // 5
    V_test, E_test = torch.from_numpy(V[:n_test]), torch.from_numpy(E[:n_test])
    V_train, E_train = torch.from_numpy(V[n_test:]), torch.from_numpy(E[n_test:])
    print(f"    (v,e) pairs: train {len(V_train)}, test {len(V_test)}  "
          f"(B is simply discarded = marginalization over B)")
    return V_train, E_train, V_test, E_test


def step2_learn_filter(V_train, E_train, settings: Settings, seed: int):
    """STEP 2：InfoNCE を最大化して、フィルタ λ と critic を同時に学習する。"""
    print("\n[2+3] Joint training of filter Lambda and critic theta by maximizing InfoNCE")
    print(f"      batch N = {settings.batch_size}  ->  "
          f"ceiling log N = {math.log(settings.batch_size):.3f} nats")

    coarse_grainer, _, history = train_rsmi(
        V_train, E_train, settings.train_steps, settings.batch_size,
        learn_filter=True, seed=seed, log_every=max(1, settings.train_steps // 10),
    )
    learned_weights = coarse_grainer.filter_weights.detach().numpy().copy()

    display_weights = align_sign(learned_weights)
    normalized = display_weights / np.abs(display_weights).max()
    print(f"    learned lambda = {np.round(display_weights, 3)}")
    print(f"    normalized     = {np.round(normalized, 3)}"
          "   (all ~1 => majority-rule block spin)")
    return learned_weights, history


def make_reference_filters(learned_weights: np.ndarray, block_size: int, seed: int) -> dict[str, np.ndarray]:
    """学習したフィルタと比較するための、代表的なフィルタたちを作る。"""
    n_v = block_size * block_size
    scale = 8.0  # 大きなスケール ⇒ ほぼ決定論的な粗視化になる

    # 市松模様：(行 + 列) が偶数なら +1、奇数なら -1
    checkerboard = np.array(
        [(-1) ** (i // block_size + i % block_size) for i in range(n_v)], dtype=float
    )

    filters = {
        "learned (RSMI)": learned_weights,
        "majority rule": scale * np.ones(n_v),     # ブロック内の多数決
        "decimation": scale * np.eye(n_v)[0],      # 左上の 1 スピンだけを残す
        "checkerboard": scale * checkerboard,      # 反強磁性的なフィルタ
    }

    random_rng = np.random.default_rng(seed + 7)
    for k in range(2):
        r = random_rng.normal(size=n_v)
        filters[f"random #{k + 1}"] = scale * r / np.abs(r).max()
    return filters


def step3_compare_filters(filters, V_train, E_train, V_test, E_test, settings: Settings, seed: int):
    """STEP 3：各フィルタについて critic だけを学習し、I(H:E) の下界を比べる。"""
    print("\n[4] Compare I(H:E) lower bounds of various filters (fresh critic, discrete h)")
    results = {}
    for name, weights in filters.items():
        coarse_grainer, critic, _ = train_rsmi(
            V_train, E_train, settings.eval_steps, settings.batch_size,
            learn_filter=False, init_weights=weights, seed=seed + 1, log_every=0,
        )
        mean, err = evaluate_infonce(coarse_grainer, critic, V_test, E_test, settings.batch_size)
        results[name] = (mean, err)

        normalized = np.round(weights / np.abs(weights).max(), 2)
        print(f"    {name:16s} lambda={normalized}  "
              f"I_NCE = {mean:.4f} ± {err:.4f} nats   ({mean / LOG2:.3f} bits)")
    print(f"    note: I(H:E) <= H(H) <= log 2 = {LOG2:.3f} nats  << log N, "
          "so the ceiling is harmless")
    return results


def step4_rg_analysis(learned_weights, block_size: int, temperature_ratios,
                      settings: Settings, rng: np.random.Generator) -> dict[float, list[np.ndarray]]:
    """STEP 4：いろいろな温度で配位を作り、学習したフィルタでくりこみ変換を繰り返す。"""
    print("\n[Analysis] Use the learned filter as an RG transformation")
    flows = {}
    for t_ratio in temperature_ratios:
        print(f"  T/Tc = {t_ratio:.2f}")
        configs = generate_configs(
            settings.rg_lattice_size, BETA_C / t_ratio, settings.rg_n_configs,
            settings.n_burn_in, n_thin=2, rng=rng, verbose=False,
        )
        flows[t_ratio] = run_rg_flow(configs, learned_weights, block_size, settings.rg_n_steps, rng)

    print("  NN correlation along the RG flow:")
    for t_ratio in temperature_ratios:
        nn_corrs = [nearest_neighbor_correlation(c) for c in flows[t_ratio]]
        print(f"    T/Tc={t_ratio:.2f}: " + "  ".join(f"{x:.3f}" for x in nn_corrs))

    print(f"  Effective coupling K along the RG flow (K_c = {BETA_C:.4f}):")
    for t_ratio in temperature_ratios:
        ks = [estimate_coupling(c) for c in flows[t_ratio]]
        print(f"    T/Tc={t_ratio:.2f}: " + "  ".join(f"{x:.3f}" for x in ks))
    return flows
