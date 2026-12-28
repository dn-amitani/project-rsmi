#!/usr/bin/env python3
"""
チッピング・凝集模型のダイナミクスの可視化（設計書 003_0_code_design.md §3.5）。RSMI の学習はしない。

  V1 kymograph_short.png     初期の約 500 スイープの時空図（毎スイープ記録）
  V2 kymograph_long.png      長時間の時空図（対数間隔で約 1,000 時刻）。凝縮体の合体と τ_coal
  V3 observables_vs_time.png ⟨max m⟩/L, p(0), 凝縮体の数。init=uniform / condensate の合流チェック
  V4 micro_steps.png         1 試行ごとの状態（chip / aggregate の判定つき）
  V5 anim_w{w}.gif           1 本のチェーンの質量分布のアニメーション（--gif）

実行例（ex03_chipping/ で実行。--outdir の既定はこのファイルと同じディレクトリの out/dynamics/）:
    python 003_1_visualize_chipping_dynamics.py --quick    # L=64, 3,000 スイープ
    python 003_1_visualize_chipping_dynamics.py           # L=256, 40,000 スイープ（numba 推奨）
    python 003_1_visualize_chipping_dynamics.py --w 0.1,0.4 --gif --show
キャッシュ（out/cache/）には読み書きせず、乱数シードも RSMI 側とは独立。
"""

import argparse
import os
import time

import matplotlib.pyplot as plt
import numpy as np

from rsmi.chipping import HAVE_NUMBA, advance, coalescence_time, make_initial_state, run_trajectory
from rsmi.config import CHIPPING_DEFAULT, CHIPPING_QUICK
from rsmi.plots_chipping import (
    plot_kymograph,
    plot_micro_steps,
    plot_observables_vs_time,
    save_animation,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize chipping-aggregation dynamics")
    parser.add_argument("--quick", action="store_true", help="L=64, 3,000 スイープ")
    parser.add_argument("--w", default="0.05,0.3333333333,1.0,5.0", help="カンマ区切りの w")
    parser.add_argument("--L", type=int, default=None)
    parser.add_argument("--rho", type=float, default=1.0)
    parser.add_argument("--sweeps", type=int, default=None, help="V2/V3/V5 の総スイープ数")
    parser.add_argument("--chains", type=int, default=8, help="V3 で平均を取るチェーン数 R")
    parser.add_argument("--m-th", type=int, default=None, help="凝縮体とみなす質量の閾値")
    parser.add_argument("--micro-w", type=float, default=1.0, help="V4 の w")
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--outdir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "out", "dynamics"))
    parser.add_argument("--gif", action="store_true", help="V5 のアニメーションも作る")
    parser.add_argument("--show", action="store_true")
    return parser.parse_args()


def merge_time(times, uniform: np.ndarray, condensate: np.ndarray, abs_tol: float = 0.01):
    """(T, R) の 2 系列が以後ずっと統計誤差内で一致し始める最初の時刻（無ければ None）。"""
    diff = np.abs(uniform.mean(1) - condensate.mean(1))
    se = np.hypot(uniform.std(1, ddof=1) / np.sqrt(uniform.shape[1]),
                  condensate.std(1, ddof=1) / np.sqrt(condensate.shape[1]))
    ok = diff <= 3 * se + abs_tol
    bad = np.flatnonzero(~ok)
    if len(bad) == 0:
        return times[0]
    return None if bad[-1] == len(ok) - 1 else times[bad[-1] + 1]


def micro_steps(L: int, w: float, rng: np.random.Generator, n_frames: int = 12, warmup: int = 30):
    """1 試行ずつ進め、状態が変わった試行を n_frames 個集める（V4）。"""
    m = make_initial_state(L, 1.0, 1, "uniform", rng)
    advance(m, w, warmup * L, rng)
    frames, notes, moved = [m[0].copy()], [f"after {warmup} sweeps"], [None]
    n_noop = 0
    for attempt in range(1, 10_000):
        before = m[0].copy()
        advance(m, w, 1, rng)
        diff = m[0] - before
        changed = np.flatnonzero(diff)
        if len(changed) == 0:
            n_noop += 1
            continue
        assert len(changed) == 2 and diff.sum() == 0, "update must move mass between two sites"
        source = int(changed[diff[changed] < 0][0])
        target = int(changed[diff[changed] > 0][0])
        assert (target - source) % L in (1, L - 1), "mass must move to a nearest neighbour"
        amount = int(diff[target])
        if before[source] == 1:
            kind = "chip = aggregate (m_i=1)"
        elif amount == before[source]:
            kind = f"aggregate ({amount} moved)"
        else:
            kind = "chip (1 moved)"
        frames.append(m[0].copy())
        notes.append(f"attempt {attempt}: {kind}, {source}->{target}"
                     + (f" [{n_noop} no-op]" if n_noop else ""))
        moved.append((source, target))
        n_noop = 0
        if len(frames) > n_frames:
            break
    return frames, notes, moved


def main() -> None:
    args = parse_args()
    preset = CHIPPING_QUICK if args.quick else CHIPPING_DEFAULT
    L = args.L or preset.L
    sweeps = args.sweeps or (3_000 if args.quick else 40_000)
    ws = [float(x) for x in args.w.split(",") if x.strip()]
    n_w, R = len(ws), args.chains
    m_th = args.m_th or max(4, int(0.05 * L))
    os.makedirs(args.outdir, exist_ok=True)
    if not args.show:
        plt.switch_backend("Agg")
    start = time.time()
    print(f"Chipping-aggregation dynamics: L={L}, rho={args.rho}, w={ws}, sweeps={sweeps}, "
          f"R={R}, backend={'numba' if HAVE_NUMBA else 'numpy'}")

    # V1：初期の時空図（各 w 1 本、1 回のベクトル化した実行）
    rng = np.random.default_rng([args.seed, 1])
    m0 = make_initial_state(L, args.rho, n_w, "uniform", rng)
    short_times = np.arange(0, min(500, sweeps) + 1)
    traj = run_trajectory(m0, np.array(ws), short_times, rng)
    print(f"  saved {plot_kymograph(traj, short_times, ws, args.outdir, 'kymograph_short.png', title=f'Early dynamics (L={L}, init=uniform)')}")

    # V2/V3：2 つの初期条件 × n_w × R 本を対数間隔の時刻で記録
    rng = np.random.default_rng([args.seed, 2])
    long_times = np.unique(np.concatenate([[0], np.geomspace(1, sweeps, 1000).astype(int)]))
    w_chain = np.repeat(ws, R)
    m0 = np.concatenate([make_initial_state(L, args.rho, n_w * R, "uniform", rng),
                         make_initial_state(L, args.rho, n_w * R, "condensate", rng)])
    traj = run_trajectory(m0, np.concatenate([w_chain, w_chain]), long_times, rng)
    traj = traj.reshape(len(long_times), 2, n_w, R, L)
    total = traj.sum(axis=-1)
    assert np.all(total == total[0, 0, 0, 0]), "total mass must be conserved"
    print(f"  saved {plot_kymograph(traj[:, 0, :, 0, :], long_times, ws, args.outdir, 'kymograph_long.png', log_time=True, title=f'Coarsening (L={L}, init=uniform, log time)')}")

    obs = {}
    for k, init in enumerate(("uniform", "condensate")):
        x = traj[:, k]
        obs[(init, "max_frac")] = x.max(axis=-1) / L
        obs[(init, "p0")] = (x == 0).mean(axis=-1)
        obs[(init, "n_cond")] = (x >= m_th).sum(axis=-1)
    n_burn_in = {w: preset.n_burn_in(w) for w in ws} if L == preset.L else {}
    print(f"  saved {plot_observables_vs_time(long_times, obs, ws, L, n_burn_in, args.outdir)}")
    print(f"  merge check (<max m>/L and p(0), uniform vs condensate; m_th={m_th}):")
    for j, w in enumerate(ws):
        t_merge = [merge_time(long_times, obs[("uniform", q)][:, j], obs[("condensate", q)][:, j])
                   for q in ("max_frac", "p0")]
        t_str = "not merged" if None in t_merge else f"merged at t ~ {max(t_merge)} sweeps"
        burn = n_burn_in.get(w)
        verdict = ""
        if burn is not None:
            verdict = "  OK (<= n_burn_in)" if None not in t_merge and max(t_merge) <= burn \
                else f"  NG (n_burn_in = {burn})"
        print(f"    w={w:.3f}: {t_str}, tau_coal ~ {coalescence_time(L, w):.0f} sweeps{verdict}")

    # V4：1 試行ごとの更新
    frames, notes, moved = micro_steps(24, args.micro_w, np.random.default_rng([args.seed, 4]))
    print(f"  saved {plot_micro_steps(frames, notes, moved, args.outdir, args.micro_w)}")

    # V5：アニメーション
    if args.gif:
        rng = np.random.default_rng([args.seed, 5])
        times = np.unique(np.linspace(0, sweeps, 150).astype(int))
        for w in ws:
            traj = run_trajectory(make_initial_state(L, args.rho, 1, "uniform", rng), w, times, rng)
            print(f"  saved {save_animation(traj[:, 0, :], times, w, args.outdir)}")

    print(f"Done in {time.time() - start:.1f}s.")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
