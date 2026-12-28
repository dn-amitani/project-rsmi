"""NaSch / VDR の基本図 J(ρ) と時空図を描く（about_NaSch_model.md の図を作る。RSMI は使わない）。

    ../../.venv/bin/python 005_0_plot_fundamental_diagram.py            # 約 4 分
    ../../.venv/bin/python 005_0_plot_fundamental_diagram.py --L 400    # 速い確認用
"""

from __future__ import annotations

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

V_MAX = 5
MODELS = [
    # (ラベル, p, p0, 初期条件, 色, 線種)
    ("NaSch p=0", 0.0, 0.0, "jam", "k", "-"),
    ("NaSch p=0.1", 0.1, 0.1, "jam", "tab:blue", "-"),
    ("NaSch p=0.25", 0.25, 0.25, "jam", "tab:green", "-"),
    ("VDR p=0.1, p0=0.5 (homog start)", 0.1, 0.5, "homog", "tab:red", "--"),
    ("VDR p=0.1, p0=0.5 (jam start)", 0.1, 0.5, "jam", "tab:red", "-"),
]


def initial_state(L: int, N: int, init: str) -> tuple[np.ndarray, np.ndarray]:
    if init == "homog":  # 等間隔・全車 v_max
        return (np.arange(N) * L // N).astype(np.int64), np.full(N, V_MAX, dtype=np.int64)
    return np.arange(N, dtype=np.int64), np.zeros(N, dtype=np.int64)  # 全車を詰めて停止


def step(x, v, L, p, p0, rng):
    """並列更新 1 ステップ。減速確率は更新前の速度で決める（VDR）。"""
    gap = (np.roll(x, -1) - x - 1) % L
    p_brake = np.where(v == 0, p0, p)
    v = np.minimum(np.minimum(v + 1, V_MAX), gap)
    v = np.where(rng.random(len(v)) < p_brake, np.maximum(v - 1, 0), v)
    return (x + v) % L, v


def mean_flow(L, N, p, p0, init, rng, burn, steps) -> float:
    x, v = initial_state(L, N, init)
    total = 0
    for t in range(burn + steps):
        x, v = step(x, v, L, p, p0, rng)
        if t >= burn:
            total += v.sum()
    return total / (steps * L)


def spacetime(L, N, p, p0, init, rng, burn, steps) -> np.ndarray:
    """(steps, L) の配列。空セルは -1、車のセルはその速度。"""
    x, v = initial_state(L, N, init)
    rows = np.full((steps, L), -1, dtype=np.int8)
    for t in range(burn + steps):
        x, v = step(x, v, L, p, p0, rng)
        if t >= burn:
            rows[t - burn, x] = v
    return rows


def plot_fundamental(rhos, flows, outdir):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    ax = axes[0]
    for label, *_, color, ls in MODELS:
        ax.plot(rhos, flows[label], ls, color=color, marker=".", label=label)
    ax.axvline(1 / (V_MAX + 1), color="gray", lw=0.8, ls=":")
    ax.text(1 / (V_MAX + 1) + 0.01, 0.02, "rho_c = 1/6 (p=0)", color="gray")
    ax.set_xlabel("density rho [cars/cell]")
    ax.set_ylabel("flow J [cars/step]")
    ax.set_title(f"Fundamental diagram, v_max={V_MAX}")
    ax.legend(fontsize=8)

    # 右：VDR の拡大。車の速さ v（原点からの直線の傾き）と波の速さ c（接線の傾き）
    ax = axes[1]
    homog = np.asarray(flows[MODELS[3][0]])
    jam = np.asarray(flows[MODELS[4][0]])
    m = rhos <= 0.5
    ax.plot(rhos[m], homog[m], "--", color="tab:red", marker=".", label="homog start (metastable free flow)")
    ax.plot(rhos[m], jam[m], "-", color="tab:red", marker=".", label="jam start (stationary)")
    v_free = V_MAX - 0.1
    r = np.linspace(0, 0.14, 10)
    ax.plot(r, v_free * r, color="tab:blue", lw=3, alpha=0.3,
            label=f"free flow: J=(v_max-p) rho, slope c=v=+{v_free:.1f}")
    fit = (rhos >= 0.2) & (rhos <= 0.5)
    slope, intercept = np.polyfit(rhos[fit], jam[fit], 1)
    r = np.linspace(0.08, 0.5, 10)
    ax.plot(r, slope * r + intercept, color="tab:purple", lw=3, alpha=0.3,
            label=f"jam branch tangent: slope c={slope:.2f}")
    r0 = 0.3
    j0 = slope * r0 + intercept
    ax.plot([0, r0], [0, j0], ":", color="k", label=f"secant at rho={r0}: v=J/rho={j0 / r0:.2f}")
    ax.set_xlabel("density rho")
    ax.set_ylabel("flow J")
    ax.set_title("VDR: hysteresis, car speed v (secant) vs wave speed c (tangent)")
    ax.set_ylim(0, 0.7)
    ax.legend(fontsize=8)
    fig.tight_layout()
    path = os.path.join(outdir, "fundamental_diagram.png")
    fig.savefig(path, dpi=110)
    plt.close(fig)
    print(f"saved {path}  (VDR jam-branch slope c = {slope:.3f})")


def plot_spacetime(L, rng, outdir, burn, steps=200, width=300):
    cases = [  # (タイトル, rho, p, p0, 初期条件)
        ("VDR rho=0.07 (free flow)", 0.07, 0.1, 0.5, "jam"),
        ("VDR rho=0.13 (phase separated)", 0.13, 0.1, 0.5, "jam"),
        ("VDR rho=0.30 (jammed)", 0.30, 0.1, 0.5, "jam"),
        ("NaSch p=0.1 rho=0.20", 0.20, 0.1, 0.1, "jam"),
    ]
    fig, axes = plt.subplots(1, len(cases), figsize=(16, 5), sharey=True)
    cmap = matplotlib.colormaps["viridis"].with_extremes(under="white")
    for ax, (title, rho, p, p0, init) in zip(axes, cases):
        st = spacetime(L, int(round(rho * L)), p, p0, init, rng, burn, steps)
        # 渋滞はリング上の 1 か所に集まるので、止まった車が最も多い位置を窓の右寄りに置く
        stopped = np.convolve(np.tile((st == 0).sum(axis=0), 2), np.ones(width // 3), "same")[L:2 * L]
        st = np.roll(st, 2 * width // 3 - int(np.argmax(stopped)), axis=1)
        im = ax.imshow(st[:, :width], origin="upper", aspect="auto", cmap=cmap,
                       vmin=0, vmax=V_MAX, interpolation="nearest")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("position x [cell]  (cars move right)")
    axes[0].set_ylabel("time t [step]  (downward)")
    fig.colorbar(im, ax=axes, label="speed v (white = empty)", shrink=0.8)
    path = os.path.join(outdir, "spacetime_examples.png")
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {path}")


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--L", type=int, default=1000)
    parser.add_argument("--burn", type=int, default=3000)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--outdir", default=os.path.join(here, "figs"))
    args = parser.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    rhos = np.r_[np.arange(0.02, 0.3, 0.01), np.arange(0.3, 1.0, 0.05)]
    flows = {}
    for label, p, p0, init, *_ in MODELS:
        flows[label] = [mean_flow(args.L, int(round(r * args.L)), p, p0, init, rng,
                                  args.burn, args.steps) for r in rhos]
        print(f"{label}: done", flush=True)
    plot_fundamental(rhos, flows, args.outdir)
    plot_spacetime(args.L, rng, args.outdir, args.burn)


if __name__ == "__main__":
    main()
