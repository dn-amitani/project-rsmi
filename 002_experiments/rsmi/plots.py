"""図 1〜5 の作成。"""

from __future__ import annotations

import os

import matplotlib.pyplot as plt
import numpy as np

from .config import BETA_C, LOG2
from .model import align_sign
from .rg import (
    correlation_function,
    estimate_coupling,
    mean_abs_magnetization,
    nearest_neighbor_correlation,
)
from .training import TrainingHistory


def save_figure(fig, outdir: str, filename: str) -> None:
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, filename), dpi=130)


def moving_average(x: np.ndarray, window: int) -> np.ndarray:
    return np.convolve(x, np.ones(window) / window, mode="valid")


def plot_training_and_filter(history: TrainingHistory, learned_weights, block_size: int,
                             n_steps: int, outdir: str) -> None:
    """図 1：学習中の I_NCE・フィルタ成分の推移と、学習後のフィルタ。"""
    fig, (ax_info, ax_weights, ax_filter) = plt.subplots(1, 3, figsize=(16, 4.2))

    # (左) I_NCE と温度の推移
    window = max(1, n_steps // 50)
    smoothed = moving_average(history.i_nce, window)
    ax_info.plot(history.i_nce, alpha=0.25, lw=0.5, color="C0")
    ax_info.plot(np.arange(len(smoothed)) + window // 2, smoothed, color="C0",
                 label="I_NCE (moving avg)")
    ax_info.axhline(LOG2, ls="--", color="gray", label="H(H) max = log 2")
    ax_info.set_xlabel("step")
    ax_info.set_ylabel("nats")
    ax_info.set_title("InfoNCE during training")
    ax_temp = ax_info.twinx()
    ax_temp.plot(history.temperature, color="C3", lw=1)
    ax_temp.set_ylabel("Gumbel temperature tau", color="C3")
    ax_info.legend(loc="center right", fontsize=8)

    # (中) フィルタ各成分の推移（各ステップで符号をそろえて表示）
    sign = np.sign(history.filter_weights.sum(axis=1, keepdims=True))
    sign[sign == 0] = 1
    aligned_history = history.filter_weights * sign
    for i in range(block_size * block_size):
        ax_weights.plot(aligned_history[:, i], label=f"lambda[{i}]")
    ax_weights.set_xlabel("step")
    ax_weights.set_title("Filter components during training")
    ax_weights.legend(fontsize=8)

    # (右) 学習後のフィルタをブロックの形で表示
    display = align_sign(learned_weights).reshape(block_size, block_size)
    vmax = np.abs(display).max()
    image = ax_filter.imshow(display, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    for (row, col), value in np.ndenumerate(display):
        ax_filter.text(col, row, f"{value:.2f}", ha="center", va="center", fontsize=12)
    ax_filter.set_title("Learned optimal filter lambda on V")
    ax_filter.set_xticks([])
    ax_filter.set_yticks([])
    plt.colorbar(image, ax=ax_filter, fraction=0.046)

    save_figure(fig, outdir, "fig1_training_filter.png")


def plot_filter_comparison(results: dict[str, tuple[float, float]], outdir: str) -> None:
    """図 2：フィルタごとの I_NCE の比較（棒グラフ）。"""
    names = list(results)
    means = [results[name][0] for name in names]
    errors = [results[name][1] for name in names]
    colors = ["C3" if name.startswith("learned") else "C0" for name in names]

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(names, means, yerr=errors, color=colors, capsize=4)
    ax.axhline(LOG2, ls="--", color="gray", label="log 2 (1 bit)")
    ax.set_ylabel("I_NCE(H:E) [nats]")
    ax.set_title("How much long-range info does each filter keep?")
    ax.legend()
    plt.setp(ax.get_xticklabels(), rotation=20)
    save_figure(fig, outdir, "fig2_filter_comparison.png")


def plot_rg_snapshots(flows, temperature_ratios, n_levels: int, outdir: str) -> None:
    """図 3：各温度・各 RG ステップでの配位のスナップショット。"""
    n_rows = len(temperature_ratios)
    fig, axes = plt.subplots(n_rows, n_levels, figsize=(2.3 * n_levels, 2.3 * n_rows))
    for row, t_ratio in enumerate(temperature_ratios):
        for level in range(n_levels):
            ax = axes[row, level]
            configs = flows[t_ratio][level]
            last_config = configs[-1]
            ax.imshow(last_config, cmap="gray", vmin=-1, vmax=1, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                size = configs.shape[1]
                ax.set_title(f"RG step {level}\n({size}x{size})", fontsize=9)
            if level == 0:
                ax.set_ylabel(f"T/Tc={t_ratio:.2f}", fontsize=10)
    fig.suptitle("Repeated coarse-graining with the learned filter: ordered / critical / disordered")
    save_figure(fig, outdir, "fig3_rg_snapshots.png")


def plot_rg_flow(flows, temperature_ratios, n_levels: int, outdir: str) -> None:
    """図 4：最近接相関と磁化が RG ステップとともにどう流れるか。"""
    fig, (ax_corr, ax_mag) = plt.subplots(1, 2, figsize=(12, 4.2))
    cmap = plt.get_cmap("coolwarm")
    levels = range(n_levels)

    for j, t_ratio in enumerate(temperature_ratios):
        nn_corrs = [nearest_neighbor_correlation(c) for c in flows[t_ratio]]
        mags = [mean_abs_magnetization(c) for c in flows[t_ratio]]
        color = cmap(j / (len(temperature_ratios) - 1))
        label = f"T/Tc={t_ratio:.2f}"
        ax_corr.plot(levels, nn_corrs, "o-", color=color, label=label)
        ax_mag.plot(levels, mags, "o-", color=color, label=label)

    ax_corr.set_xlabel("RG step")
    ax_corr.set_ylabel("<s_i s_i+1>")
    ax_corr.set_title("Flow of effective coupling (NN correlation)")
    ax_mag.set_xlabel("RG step")
    ax_mag.set_ylabel("<|m|>")
    ax_mag.set_title("Flow of |magnetization| of coarse-grained spins")
    for ax in (ax_corr, ax_mag):
        ax.set_ylim(-0.05, 1.05)
        ax.legend(fontsize=8)
    save_figure(fig, outdir, "fig4_rg_flow.png")


def plot_coupling_flow(flows, temperature_ratios, n_levels: int, outdir: str,
                       k_max: float = 2.0) -> None:
    """
    図 6：実効結合 K の繰り込み群フロー。

    各 RG ステップの配位を最近接イジング模型 βH' = -K' Σ s_i s_j で近似し、K' を推定する。
    (左) K の RG ステップ依存性、(右) RG 写像 K → K'（対角線との交点が固定点）。
    """
    fig, (ax_steps, ax_map) = plt.subplots(1, 2, figsize=(12, 4.6))
    cmap = plt.get_cmap("coolwarm")
    levels = np.arange(n_levels)

    all_k = []
    for j, t_ratio in enumerate(temperature_ratios):
        ks = np.array([estimate_coupling(c, k_max=k_max) for c in flows[t_ratio]])
        all_k.append(ks)
        color = cmap(j / max(1, len(temperature_ratios) - 1))
        label = f"T/Tc={t_ratio:.2f} (K0={BETA_C / t_ratio:.3f})"
        ax_steps.plot(levels, ks, "o-", color=color, label=label)

        # 右図：K_n → K_{n+1} をコブウェブ図で結ぶ
        ax_map.plot(ks[:-1], ks[1:], "o", color=color, label=label)
        for k_now, k_next in zip(ks[:-1], ks[1:]):
            ax_map.annotate("", xy=(k_next, k_next), xytext=(k_now, k_now),
                            arrowprops=dict(arrowstyle="->", color=color, lw=1.0, alpha=0.6))
            ax_map.plot([k_now, k_now, k_next], [k_now, k_next, k_next],
                        ":", color=color, lw=0.8)

    ax_steps.axhline(BETA_C, ls="--", color="gray", lw=1, label=f"K_c = {BETA_C:.4f}")
    ax_steps.set_xlabel("RG step")
    ax_steps.set_ylabel("effective coupling K = beta J")
    ax_steps.set_title("RG flow of the coupling K")
    ax_steps.set_xticks(levels)

    k_upper = min(k_max, max(float(np.max(all_k)), BETA_C) * 1.1)
    diag = np.array([0.0, k_upper])
    ax_map.plot(diag, diag, "k-", lw=0.8, label="K' = K")
    ax_map.axvline(BETA_C, ls="--", color="gray", lw=1)
    ax_map.axhline(BETA_C, ls="--", color="gray", lw=1)
    ax_map.set_xlabel("K (before coarse-graining)")
    ax_map.set_ylabel("K' (after coarse-graining)")
    ax_map.set_title("RG map K -> K'  (fixed points on the diagonal)")

    for ax in (ax_steps, ax_map):
        ax.set_ylim(-0.02, k_upper)
        ax.legend(fontsize=7)
    ax_map.set_xlim(-0.02, k_upper)
    save_figure(fig, outdir, "fig6_coupling_flow.png")


def plot_critical_correlation(critical_flow, block_size: int, lattice_size: int, outdir: str) -> None:
    """図 5：T = Tc で、各 RG ステップの相関関数が 1 本のべき則 r^(-1/4) に乗ることを確認。"""
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for level, configs in enumerate(critical_flow):
        G = correlation_function(configs)
        L_level = configs.shape[1]
        r = np.arange(1, max(2, L_level // 4))
        if len(r) < 2:
            continue
        # 粗視化した格子での距離 r は、元の格子では r × block_size^level に相当する
        physical_r = r * block_size ** level
        ax.loglog(physical_r, G[r], "o-", ms=3, label=f"RG step {level} (L={L_level})")

    r_ref = np.array([block_size, lattice_size / 4])
    ax.loglog(r_ref, 0.9 * (r_ref / block_size) ** (-0.25), "k--",
              label="slope -eta = -1/4 (exact)")
    ax.set_xlabel("physical distance r (original lattice units)")
    ax.set_ylabel("G(r) = <s(0)s(r)>")
    ax.set_title("Self-similarity at T = Tc")
    ax.legend(fontsize=8)
    save_figure(fig, outdir, "fig5_critical_correlation.png")
