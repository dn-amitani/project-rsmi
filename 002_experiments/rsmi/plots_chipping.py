"""003 の図：Fig. 12a/b 相当・補助図（plots.py に相当）と、ダイナミクスの可視化 V1〜V5（§3.5）。"""

from __future__ import annotations

import os

import matplotlib.pyplot as plt
import numpy as np

from .chipping import coalescence_time
from .config import LOG2, W_C
from .experiment_chipping import SimulationStats, WResult, condensate_mi_bound, filter_uniformity


def save_figure(fig, outdir: str, filename: str) -> str:
    fig.tight_layout()
    path = os.path.join(outdir, filename)
    fig.savefig(path, dpi=130)
    return path


def _nearest(results: list[WResult], targets) -> list[WResult]:
    picked = []
    for t in targets:
        r = min(results, key=lambda r: abs(r.w - t))
        if r not in picked:
            picked.append(r)
    return picked


# =============================================================================
# RSMI の結果
# =============================================================================
def plot_mass_distribution(stats_list: list[SimulationStats], outdir: str) -> str:
    """fig12a：1 サイトの質量分布 p(m)（log-log）。"""
    fig, ax = plt.subplots(figsize=(6.5, 4.6))
    for k, stats in enumerate(stats_list):
        m = np.arange(len(stats.p_m))
        mask = (m >= 1) & (stats.p_m > 0)
        ax.loglog(m[mask], stats.p_m[mask], "o", ms=3, color=f"C{k}",
                  label=f"w={stats.w:.2f}  (p(0)={stats.p0:.2f})")
    L = stats_list[0].L
    m_ref = np.array([2.0, L / 4])
    ax.loglog(m_ref, 0.3 * m_ref ** -2.5, "k--", lw=1, label=r"$m^{-5/2}$ (guide)")
    ax.set_xlabel("m")
    ax.set_ylabel("p(m)")
    ax.set_title(f"Single-site mass distribution (L={L}, rho=1)")
    ax.legend(fontsize=8)
    return save_figure(fig, outdir, "fig12a_mass_distribution.png")


def plot_rsmi_vs_w(results: list[WResult], outdir: str, L: int, block_size: int,
                   buffer_width: int) -> str:
    """fig12b：最大 RSMI vs w。主系列 = I_hard の seed 最大、補助 = I_hard 平均・I_soft 最大。"""
    rows = [r.row() for r in results]
    w = np.array([r["w"] for r in rows])
    fig, ax = plt.subplots(figsize=(7, 4.6))
    ax.errorbar(w, [r["I_hard_max"] for r in rows], yerr=[r["I_hard_max_err"] for r in rows],
                fmt="o-", color="C3", capsize=3, label="max over seeds of I_hard (test, hard h)")
    mean = np.array([r["I_hard_mean"] for r in rows])
    sem = np.array([r["I_hard_sem"] for r in rows])
    ax.fill_between(w, mean - sem, mean + sem, color="C0", alpha=0.2)
    ax.plot(w, mean, ".-", color="C0", lw=1, label="mean ± sem of I_hard over seeds")
    ax.plot(w, [r["I_soft_max"] for r in rows], "s--", ms=4, color="C2", lw=1,
            label="max I_soft (training EMA, soft h)")
    ax.axvline(W_C, color="gray", lw=4, alpha=0.4, label="w_c = 1/3")
    ax.axhline(condensate_mi_bound(L, block_size, buffer_width), color="k", ls=":", lw=1,
               label="I(V:E) of a single condensate (§8.2)")
    ax.set_xlabel("w (aggregation rate)")
    ax.set_ylabel("RSMI  I(H:E) [nats]")
    ax.set_ylim(bottom=0)
    ax.set_title(f"Optimal RSMI vs w  (L={L}, L_V={block_size}, L_B={buffer_width})")
    ax.legend(fontsize=7)
    return save_figure(fig, outdir, "fig12b_rsmi_vs_w.png")


def plot_filters(results: list[WResult], outdir: str) -> str:
    """fig_filters：各 w の学習済み Λ（best seed、符号揃え済み）。"""
    n = len(results)
    n_cols = min(5, n)
    n_rows = (n + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.0 * n_cols, 2.5 * n_rows), squeeze=False)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    for ax, r in zip(axes.ravel(), results):
        best = r.best
        weights = np.asarray(r.weights[best])
        weights = weights[:, 0] if weights.ndim == 2 else weights
        uniformity, _ = filter_uniformity(weights)
        ax.bar(np.arange(len(weights)), weights, color="C0")
        ax.axhline(0, color="k", lw=0.5)
        bias_str = (f"corr(h,sum m)={r.h_corr[best]:.2f}" if r.h_type == "integer"
                    else f"b={float(np.ravel(r.biases[best])[0]):.2f}")
        ax.set_title(f"w={r.w:.2f}  unif={uniformity:.2f}\n{bias_str}  I={r.i_hard[best]:.3f}",
                     fontsize=8)
        ax.set_xlabel("site in V", fontsize=8)
    fig.suptitle("Learned filters Lambda (best seed): uniform => coarse-graining = mass average")
    return save_figure(fig, outdir, "fig_filters.png")


def plot_training(results: list[WResult], outdir: str, targets=(0.1, W_C, 1.0)) -> str:
    """fig_training：代表的な w の I_NCE 学習曲線（生値 + EMA）と ε スケジュール。"""
    picked = _nearest(results, targets)
    fig, axes = plt.subplots(1, len(picked), figsize=(5 * len(picked), 3.8), squeeze=False)
    for ax, r in zip(axes[0], picked):
        history = r.histories[r.best]
        ax.plot(history.i_nce, color="C0", alpha=0.25, lw=0.5, label="I_NCE (raw)")
        ax.plot(history.i_nce_ema, color="C0", label="I_NCE (EMA)")
        ax.axhline(LOG2, ls="--", color="gray", lw=1, label="log 2")
        ax.set_ylim(-0.1, max(LOG2, float(np.nanmax(history.i_nce_ema))) + 0.1)
        ax.set_xlabel("step")
        ax.set_ylabel("nats")
        ax.set_title(f"w={r.w:.2f} (best seed, {len(history.i_nce)} steps)")
        ax_t = ax.twinx()
        ax_t.plot(history.temperature, color="C3", lw=1)
        ax_t.set_ylabel("Gumbel temperature eps", color="C3")
        ax.legend(fontsize=7, loc="lower right")
    return save_figure(fig, outdir, "fig_training.png")


def plot_observables(stats_list: list[SimulationStats], outdir: str) -> str:
    """fig_observables：⟨max m⟩/L, p(0) の w 依存と C(r)。"""
    w = np.array([s.w for s in stats_list])
    fig, (ax_obs, ax_corr) = plt.subplots(1, 2, figsize=(12, 4.2))
    ax_obs.plot(w, [s.max_frac for s in stats_list], "o-", label="<max m>/L")
    ax_obs.plot(w, [s.p0 for s in stats_list], "s-", label="p(0)")
    w_dense = np.linspace(max(w.min(), 1e-3), w.max(), 200)
    frac = np.clip(1 - (np.sqrt(1 / w_dense + 1) - 1), 0, None)
    ax_obs.plot(w_dense, frac, "k:", lw=1, label="1 - rho_c(w)/rho  (L -> inf)")
    ax_obs.axvline(W_C, color="gray", lw=4, alpha=0.4, label="w_c = 1/3")
    ax_obs.set_xlabel("w")
    ax_obs.set_title("Order parameters")
    ax_obs.legend(fontsize=8)

    cmap = plt.get_cmap("viridis")
    for k, s in enumerate(stats_list):
        r = np.arange(1, len(s.corr))
        ax_corr.plot(r, s.corr[1:], color=cmap(k / max(1, len(stats_list) - 1)), lw=1,
                     label=f"w={s.w:.2f}")
    ax_corr.axhline(0, color="k", lw=0.5)
    ax_corr.set_xlabel("r")
    ax_corr.set_ylabel("C(r) = <m_i m_i+r> - rho^2")
    ax_corr.set_title("Two-point correlation")
    ax_corr.legend(fontsize=6, ncol=2)
    return save_figure(fig, outdir, "fig_observables.png")


def plot_controls(controls: dict[float, dict[str, tuple[float, float, float]]], outdir: str) -> str:
    """fig_filter_comparison：対照フィルタとの比較（§6.2）。"""
    ws = list(controls)
    names = list(next(iter(controls.values())))
    fig, ax = plt.subplots(figsize=(1.6 * len(names) * len(ws) / 2 + 4, 4.2))
    width = 0.8 / len(ws)
    x = np.arange(len(names))
    for k, w in enumerate(ws):
        means = [controls[w][n][0] for n in names]
        errs = [controls[w][n][1] for n in names]
        ax.bar(x + (k - (len(ws) - 1) / 2) * width, means, width, yerr=errs, capsize=3,
               label=f"w={w:.2f}")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=20)
    ax.axhline(LOG2, ls="--", color="gray", lw=1, label="log 2")
    ax.set_ylabel("I_hard(H:E) [nats]")
    ax.set_title("Learned filter vs. control filters (threshold b* / offsets beta learned for each)")
    ax.legend(fontsize=8)
    return save_figure(fig, outdir, "fig_filter_comparison.png")


def plot_ablation(name: str, ablation: dict[str, list[WResult]], outdir: str,
                  description: str = "") -> str:
    fig, ax = plt.subplots(figsize=(6.5, 4.3))
    for k, (label, results) in enumerate(ablation.items()):
        rows = [r.row() for r in results]
        w = [r["w"] for r in rows]
        ax.errorbar(w, [r["I_hard_max"] for r in rows], yerr=[r["I_hard_max_err"] for r in rows],
                    fmt="o-", color=f"C{k}", capsize=3, label=f"{label} (I_hard)")
        ax.plot(w, [r["I_soft_max"] for r in rows], "--", color=f"C{k}", lw=1, alpha=0.7)
    ax.axvline(W_C, color="gray", lw=4, alpha=0.4)
    ax.set_xlabel("w")
    ax.set_ylabel("RSMI [nats]  (solid: I_hard, dashed: I_soft)")
    ax.set_ylim(bottom=0)
    ax.set_title(f"Ablation {name}: {description}")
    ax.legend(fontsize=7)
    return save_figure(fig, outdir, f"fig_ablation_{name}.png")


# =============================================================================
# ダイナミクスの可視化 V1〜V5（§3.5）
# =============================================================================
def _color_range(L: int) -> dict:
    return dict(vmin=0.0, vmax=float(np.log1p(L)))


def plot_kymograph(trajectories: np.ndarray, times: np.ndarray, ws, outdir: str,
                   filename: str, log_time: bool = False, title: str = "") -> str:
    """V1/V2：時空図。trajectories (T, n_w, L)（各 w の 1 本目のチェーン）。"""
    n_w, L = trajectories.shape[1], trajectories.shape[2]
    fig, axes = plt.subplots(1, n_w, figsize=(3.4 * n_w, 5.2), squeeze=False, sharey=True)
    image = None
    for k, ax in enumerate(axes[0]):
        data = np.log1p(trajectories[:, k, :])
        if log_time:
            y = np.asarray(times, dtype=float) + 1.0
            edges = np.concatenate([[y[0] * 0.9], np.sqrt(y[:-1] * y[1:]), [y[-1] * 1.1]])
            image = ax.pcolormesh(np.arange(L + 1) - 0.5, edges, data, cmap="magma",
                                  shading="flat", **_color_range(L))
            ax.set_yscale("log")
            tau = coalescence_time(L, ws[k])
            if np.isfinite(tau) and tau <= y[-1]:
                ax.axhline(tau, color="cyan", ls="--", lw=1, label="tau_coal")
                ax.legend(fontsize=7, loc="lower right")
        else:
            image = ax.imshow(data, aspect="auto", origin="lower", cmap="magma",
                              interpolation="nearest",
                              extent=(-0.5, L - 0.5, times[0] - 0.5, times[-1] + 0.5),
                              **_color_range(L))
        ax.set_title(f"w={ws[k]:.3g}")
        ax.set_xlabel("site i")
    axes[0, 0].set_ylabel("time [sweeps]" + (" + 1 (log)" if log_time else ""))
    fig.suptitle(title)
    fig.colorbar(image, ax=axes[0].tolist(), label="log1p(m_i)", fraction=0.02)
    path = os.path.join(outdir, filename)
    fig.savefig(path, dpi=130)
    return path


def plot_observables_vs_time(times: np.ndarray, obs: dict, ws, L: int, n_burn_in: dict,
                             outdir: str) -> str:
    """
    V3：⟨max m⟩/L, p(0), 凝縮体の数の時系列（uniform と condensate の 2 初期条件、平均 ± 標準誤差）。
    obs[(init, quantity)] の形は (T, n_w, R)。
    """
    quantities = [("max_frac", "<max m>/L"), ("p0", "p(0)"), ("n_cond", "# condensates (m >= m_th)")]
    t = np.asarray(times, dtype=float) + 1.0
    n_w = len(ws)
    fig, axes = plt.subplots(len(quantities), n_w, figsize=(3.4 * n_w, 8.5), squeeze=False,
                             sharex=True)
    for col, w in enumerate(ws):
        for row, (key, label) in enumerate(quantities):
            ax = axes[row, col]
            for k, init in enumerate(("uniform", "condensate")):
                x = obs[(init, key)][:, col, :]
                mean = x.mean(axis=1)
                se = x.std(axis=1, ddof=1) / np.sqrt(x.shape[1]) if x.shape[1] > 1 else 0 * mean
                ax.plot(t, mean, color=f"C{k}", lw=1, label=f"init={init}")
                ax.fill_between(t, mean - se, mean + se, color=f"C{k}", alpha=0.25)
            if key == "max_frac":
                ref = obs[("uniform", key)][:, col, :].mean(axis=1)
                i_ref = np.searchsorted(t, 10.0)
                if i_ref < len(t) and ref[i_ref] > 0:
                    ax.plot(t, ref[i_ref] * np.sqrt(t / t[i_ref]), "k:", lw=1, label="t^(1/2)")
                ax.set_ylim(0, 1.05)
            tau = coalescence_time(L, w)
            if np.isfinite(tau) and tau <= t[-1]:
                ax.axvline(tau, color="C3", ls="--", lw=1, label="tau_coal")
            if n_burn_in.get(w) and n_burn_in[w] <= t[-1]:
                ax.axvline(n_burn_in[w], color="gray", ls="-.", lw=1, label="n_burn_in")
            ax.set_xscale("log")
            if row == 0:
                ax.set_title(f"w={w:.3g}")
            if col == 0:
                ax.set_ylabel(label)
            if row == len(quantities) - 1:
                ax.set_xlabel("time [sweeps] + 1")
    axes[0, 0].legend(fontsize=6)
    fig.suptitle("Relaxation from two initial conditions (mean ± s.e. over chains)")
    return save_figure(fig, outdir, "observables_vs_time.png")


def plot_micro_steps(frames: list[np.ndarray], notes: list[str], moved: list[tuple],
                     outdir: str, w: float) -> str:
    """V4：1 試行ごとの状態の棒グラフ。moved[k] = (出発サイト, 到着サイト) または None。"""
    n = len(frames)
    n_cols = 4
    n_rows = (n + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.0 * n_cols, 2.2 * n_rows),
                             squeeze=False, sharey=True)
    y_max = max(int(f.max()) for f in frames) + 1
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    for k, (ax, m) in enumerate(zip(axes.ravel(), frames)):
        colors = np.array(["C0"] * len(m), dtype=object)
        if moved[k] is not None:
            colors[moved[k][0]] = "C3"
            colors[moved[k][1]] = "C2"
        ax.bar(np.arange(len(m)), m, color=list(colors))
        if k > 0:
            # 直前の状態を枠線で重ねる（全量が移動して 0 になった出発サイトも見えるように）
            ax.bar(np.arange(len(m)), frames[k - 1], fill=False, edgecolor="gray", lw=0.6)
        ax.set_ylim(0, y_max)
        ax.set_title(notes[k], fontsize=8)
        ax.set_xticks([])
    fig.suptitle(f"Microscopic moves (w={w:g}, total mass {int(frames[0].sum())} conserved): "
                 "red = source, green = target, outline = previous state")
    return save_figure(fig, outdir, "micro_steps.png")


def save_animation(trajectory: np.ndarray, times: np.ndarray, w: float, outdir: str,
                   fps: int = 15) -> str:
    """V5：1 本のチェーンの m_i（log1p）の棒グラフのアニメーション（Pillow で GIF 保存）。"""
    from matplotlib.animation import FuncAnimation, PillowWriter

    L = trajectory.shape[1]
    fig, ax = plt.subplots(figsize=(7, 3.2))
    bars = ax.bar(np.arange(L), np.log1p(trajectory[0]), width=1.0, color="C0")
    ax.set_ylim(0, np.log1p(L))
    ax.set_xlabel("site i")
    ax.set_ylabel("log1p(m_i)")
    title = ax.set_title("")

    def update(k):
        for bar, value in zip(bars, np.log1p(trajectory[k])):
            bar.set_height(value)
        title.set_text(f"w={w:g}  t={int(times[k])} sweeps  <max m>/L={trajectory[k].max() / L:.2f}")
        return list(bars) + [title]

    animation = FuncAnimation(fig, update, frames=len(trajectory), blit=False)
    path = os.path.join(outdir, f"anim_w{w:g}.gif")
    animation.save(path, writer=PillowWriter(fps=fps))
    plt.close(fig)
    return path
