#!/usr/bin/env python3
"""
チッピング・凝集模型のシミュレータ（rsmi/chipping.py）が物理的に正しく動くかを、
小さな系で理論値と定量比較する（解説書 003_1_dynamics_guide.md §4）。図は作らない。

  P1 w=0 の定常分布 = 有限 L のゼロレンジ過程の厳密解
  P2 定常状態での空サイト数の収支（厳密な恒等式） p(1) + w(1 − p(0)) = (1+w) P(m_i=0, m_{i+1}>0)
  P3 孤立した凝縮体のランダムウォーク：平均二乗変位 = w/(1+w) × スイープ数
  P4 距離 L/2 の 2 凝縮体の合体時間 = τ_coal = (L²/8)(1+w)/w
  P5 相転移：⟨max m⟩/L が流体相（w < 1/3）では L とともに減り、凝縮相では 1 − ρ_c(w)/ρ に収束

実行例（ex03_chipping/ で実行。numba ありで 1 分弱）:
    python 003_1_check_chipping_physics.py
"""

import argparse
import time
from math import comb

import numpy as np

from rsmi.chipping import HAVE_NUMBA, advance, coalescence_time, make_initial_state, rho_c

RESULTS: list[bool] = []


def report(name: str, ok: bool, detail: str) -> None:
    RESULTS.append(ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")


def check_w0_exact(rng: np.random.Generator, L: int = 32, R: int = 256) -> None:
    """P1：w=0 は積測度。総質量 M=L 固定の有限系では p(k) = C(M−k+L−2, L−2) / C(M+L−1, L−1)。"""
    m = make_initial_state(L, 1.0, R, "uniform", rng)
    advance(m, 0.0, 500 * L, rng)
    k_max = 8
    counts = np.zeros(k_max)
    n = 0
    for _ in range(200):
        advance(m, 0.0, 5 * L, rng)
        counts += np.bincount(m.ravel(), minlength=k_max)[:k_max]
        n += m.size
    p_sim = counts / n
    p_exact = np.array([comb(L - k + L - 2, L - 2) / comb(2 * L - 1, L - 1) for k in range(k_max)])
    err = np.abs(p_sim - p_exact).max()
    print(f"    k        : {list(range(k_max))}")
    print(f"    p_sim(k) : {np.round(p_sim, 4).tolist()}")
    print(f"    p_exact  : {np.round(p_exact, 4).tolist()}   (L→∞ では (1/2)^(k+1))")
    report("P1 w=0 stationary p(m)", err < 0.005, f"max |p_sim − p_exact| = {err:.4f} (< 0.005)")


def check_balance(rng: np.random.Generator, ws, L: int = 32, R: int = 256) -> None:
    """P2：空サイトの生成率と消滅率の釣り合い（どの w・L でも定常状態で厳密に成り立つ）。"""
    for w in ws:
        m = make_initial_state(L, 1.0, R, "uniform", rng)
        advance(m, w, int(max(2_000, 3 * coalescence_time(L, w))) * L, rng)
        gain = np.zeros(R)
        loss = np.zeros(R)
        n_meas = 100
        for _ in range(n_meas):
            advance(m, w, 5 * L, rng)
            p0 = (m == 0).mean(1)
            p1 = (m == 1).mean(1)
            q = ((m == 0) & (np.roll(m, -1, axis=1) > 0)).mean(1)
            gain += p1 + w * (1 - p0)
            loss += (1 + w) * q
        d = (gain - loss) / n_meas
        se = d.std(ddof=1) / np.sqrt(R)
        report(f"P2 balance w={w:.3f}", abs(d.mean()) < 4 * se + 1e-3,
               f"gain={gain.mean() / n_meas:.4f}, loss={loss.mean() / n_meas:.4f}, "
               f"diff={d.mean():+.5f} ± {se:.5f}")


def check_condensate_diffusion(rng: np.random.Generator, ws, L: int = 64, R: int = 4_000, T: int = 40) -> None:
    """P3：凝縮体は 1 スイープあたり確率 w/(1+w) で ±1 動く → MSD(t) = w/(1+w)·t。"""
    for w in ws:
        m = np.zeros((R, L), dtype=np.int32)
        m[:, 0] = L
        pos = np.zeros(R)
        prev = np.zeros(R, dtype=int)
        sq = np.empty((T, R))
        for t in range(T):
            advance(m, w, L, rng)
            now = m.argmax(axis=1)
            pos += (now - prev + L // 2) % L - L // 2  # 周期境界をまたぐ移動をほどく
            prev = now
            sq[t] = pos ** 2
        tt = np.arange(1, T + 1)
        slopes = (sq * tt[:, None]).sum(0) / (tt * tt).sum()  # チェーンごとの MSD/t の最小二乗推定
        slope, se = slopes.mean(), slopes.std(ddof=1) / np.sqrt(R)
        expect = w / (1 + w)
        report(f"P3 diffusion w={w:.3f}", abs(slope - expect) < 4 * se,
               f"MSD/t = {slope:.4f} ± {se:.4f}, theory w/(1+w) = {expect:.4f}")


def check_coalescence(rng: np.random.Generator, cases, R: int = 1_000) -> None:
    """P4：質量 L/2 ずつの 2 凝縮体を距離 L/2 に置き、1 つにまとまるまでの平均スイープ数。"""
    for L, w in cases:
        m = np.zeros((R, L), dtype=np.int32)
        m[:, 0] = L // 2
        m[:, L // 2] = L // 2
        # 初期の片方の質量 L/2 を、凝縮分率 (1−ρ_c) の 1/4 だけ上回ったら「合体した」とみなす
        threshold = 0.5 * L + 0.25 * (1 - rho_c(w)) * L
        tau = coalescence_time(L, w)
        hit = np.full(R, -1)
        t = 0
        while (hit < 0).any() and t < 20 * tau:
            advance(m, w, L, rng)
            t += 1
            hit[(hit < 0) & (m.max(axis=1) > threshold)] = t
        mean = hit[hit > 0].mean()
        se = hit[hit > 0].std(ddof=1) / np.sqrt((hit > 0).sum())
        report(f"P4 coalescence L={L} w={w:.3f}", abs(mean / tau - 1) < 0.1 and (hit > 0).all(),
               f"mean = {mean:.0f} ± {se:.0f} sweeps, tau_coal = {tau:.0f}")


def check_phase(rng: np.random.Generator, ws, Ls=(32, 64, 128), R: int = 64) -> None:
    """P5：凝縮分率 ⟨max m⟩/L の L 依存性。熱力学極限では max(0, 1 − ρ_c(w)/ρ)。"""
    for w in ws:
        fracs = []
        for L in Ls:
            m = make_initial_state(L, 1.0, R, "condensate", rng)
            advance(m, w, int(min(20_000, max(2_000, 3 * coalescence_time(L, w)))) * L, rng)
            v = []
            for _ in range(50):
                advance(m, w, 20 * L, rng)
                v.append(m.max(axis=1).mean() / L)
            fracs.append(float(np.mean(v)))
        theory = max(0.0, 1 - rho_c(w))
        detail = f"<max m>/L at L={list(Ls)}: {np.round(fracs, 3).tolist()}, theory (L→∞) = {theory:.3f}"
        if theory == 0.0:
            ok = all(a > b for a, b in zip(fracs, fracs[1:]))
            detail += "  (fluid: should decrease with L)"
        else:
            ok = abs(fracs[-1] - theory) < 0.05
            detail += "  (condensed: should approach theory as L grows)"
        report(f"P5 phase w={w:.3f}", ok, detail)


def main() -> None:
    parser = argparse.ArgumentParser(description="Quantitative physics checks of the chipping model")
    parser.add_argument("--seed", type=int, default=2024)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    start = time.time()
    print(f"Physics checks (rho=1, w_c=1/3, backend={'numba' if HAVE_NUMBA else 'numpy'})")
    check_w0_exact(rng)
    check_balance(rng, [0.05, 1 / 3, 1.0, 5.0])
    check_condensate_diffusion(rng, [0.2, 1.0, 5.0])
    check_coalescence(rng, [(32, 1.0), (32, 5.0), (48, 5.0)])
    check_phase(rng, [0.05, 1.0, 5.0])
    n_ok = sum(RESULTS)
    print(f"{n_ok}/{len(RESULTS)} checks passed in {time.time() - start:.1f}s.")
    raise SystemExit(0 if n_ok == len(RESULTS) else 1)


if __name__ == "__main__":
    main()
