"""学習したフィルタを「くりこみ変換」として使う処理と、物理量の計算。"""

from __future__ import annotations

import numpy as np


def coarse_grain_once(
    configs: np.ndarray, filter_weights: np.ndarray, block_size: int, rng: np.random.Generator
) -> np.ndarray:
    """
    配位全体を block_size × block_size のブロックに分け、各ブロックに同じフィルタを
    適用して 1 スピンにする。格子サイズは L → L / block_size になる。

    決定論的な版：h = sign(λ · v)。λ · v がほぼ 0 のときはランダムに ±1 を選ぶ。
    """
    n, L, _ = configs.shape
    b = block_size
    L_new = L // b
    usable = configs[:, :L_new * b, :L_new * b]  # 割り切れない端は捨てる

    # (n, L, L) → (n, L_new, b, L_new, b) → (n, L_new, L_new, b, b) → (n, L_new, L_new, b*b)
    blocks = usable.reshape(n, L_new, b, L_new, b)
    blocks = blocks.transpose(0, 1, 3, 2, 4)
    blocks = blocks.reshape(n, L_new, L_new, b * b).astype(np.float32)

    logit = blocks @ filter_weights.astype(np.float32)  # (n, L_new, L_new)

    random_spin = rng.choice(np.array([-1, 1], dtype=np.int8), size=logit.shape)
    eps = 1e-6
    h = np.where(logit > eps, 1, np.where(logit < -eps, -1, random_spin))
    return h.astype(np.int8)


def run_rg_flow(
    configs: np.ndarray, filter_weights: np.ndarray, block_size: int,
    n_steps: int, rng: np.random.Generator,
) -> list[np.ndarray]:
    """くりこみ変換を n_steps 回繰り返す。戻り値の第 k 要素が k 回目の粗視化後の配位。"""
    levels = [configs]
    for _ in range(n_steps):
        levels.append(coarse_grain_once(levels[-1], filter_weights, block_size, rng))
    return levels


def nearest_neighbor_correlation(configs: np.ndarray) -> float:
    """最近接相関 ⟨s_i s_{i+1}⟩（実効的な結合の強さの目安）。x, y 方向の平均。"""
    s = configs.astype(np.float32)
    corr_x = np.mean(s * np.roll(s, 1, axis=2))
    corr_y = np.mean(s * np.roll(s, 1, axis=1))
    return 0.5 * (corr_x + corr_y)


def estimate_coupling(configs: np.ndarray, k_max: float = 2.0, n_iter: int = 60) -> float:
    """
    配位を最近接イジング模型 βH = -K Σ_<ij> s_i s_j で近似したときの実効結合 K を、
    擬似尤度（各スピンの条件付き確率の積）の最大化で推定する。

        P(s_i | 近傍) = exp(K s_i h_i) / (2 cosh(K h_i)),   h_i = 4 近傍スピンの和

    対数擬似尤度の K 微分 ⟨s_i h_i⟩ - ⟨|h_i| tanh(K |h_i|)⟩ は K について単調減少なので、
    二分法でゼロ点を求める。全スピンがそろった配位では K → ∞ になるので k_max で打ち切る。
    """
    s = configs.astype(np.float32)
    h = (np.roll(s, 1, axis=1) + np.roll(s, -1, axis=1)
         + np.roll(s, 1, axis=2) + np.roll(s, -1, axis=2))
    mean_sh = float(np.mean(s * h))
    abs_h = np.abs(h)
    p2 = float(np.mean(abs_h == 2))
    p4 = float(np.mean(abs_h == 4))

    def gradient(k: float) -> float:
        return mean_sh - 2 * p2 * np.tanh(2 * k) - 4 * p4 * np.tanh(4 * k)

    lo, hi = -k_max, k_max
    if gradient(hi) >= 0:
        return k_max
    if gradient(lo) <= 0:
        return -k_max
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        if gradient(mid) > 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def mean_abs_magnetization(configs: np.ndarray) -> float:
    """配位ごとの磁化 |m| を、全配位で平均したもの。"""
    magnetization = configs.astype(np.float32).mean(axis=(1, 2))
    return float(np.mean(np.abs(magnetization)))


def correlation_function(configs: np.ndarray) -> np.ndarray:
    """
    G(r) = ⟨s(0) s(r)⟩ を r = 0..L/2-1 について計算する（x, y 方向の平均）。

    自己相関は「フーリエ変換 → 絶対値の 2 乗 → 逆フーリエ変換」で一度に求められる
    （ウィーナー＝ヒンチンの定理）。
    """
    _, L, _ = configs.shape
    spectrum = np.fft.fft2(configs.astype(np.float64))
    autocorr = np.fft.ifft2(np.abs(spectrum) ** 2).real.mean(axis=0) / (L * L)
    half = L // 2
    return 0.5 * (autocorr[0, :half] + autocorr[:half, 0])
