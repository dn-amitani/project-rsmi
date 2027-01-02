"""NaSch / VDR リングのシミュレータ（ex05_NaSch/01_spec_report/010r_nasch_system.md §2）。

独立な R 本のランを (R, N) 配列でまとめて並列更新する。車 i の前車は i+1（周期）。
追い越しがないので、この添字が車列順と車両 ID を兼ねる。位置は巻き戻さない
（unwrapped）整数 X で持ち、周回をまたいだ変位も追える。セル位置は X % L。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Trajectory:
    """測定区間の記録。v は規則 4 で使った速度（= 直前の移動量）。"""

    v: np.ndarray          # (R, T, N) int8：車列順の速度
    x0: np.ndarray         # (R, N) int64：測定開始直前の unwrapped 位置
    flow: np.ndarray       # (R, burn + T) float：各ステップのリング平均流量 J = Σv / L
    longest_jam: np.ndarray  # (R, (burn + T) // jam_every)：停止車が車列で連続する最大台数
    jam_every: int
    init: np.ndarray       # (R,) str：各ランの初期条件


def initial_state(R: int, L: int, N: int, inits, v_max: int) -> tuple[np.ndarray, np.ndarray]:
    """jam：全車を詰めて停止。homog：等間隔・速度 min(v_max, 空き)。"""
    X = np.empty((R, N), dtype=np.int64)
    v = np.zeros((R, N), dtype=np.int64)
    for r, kind in enumerate(inits):
        if kind == "jam":
            X[r] = np.arange(N)
        elif kind == "homog":
            X[r] = np.arange(N) * L // N
            v[r] = np.minimum(v_max, gaps(X[r:r + 1], L)[0])
        else:
            raise ValueError(f"unknown init {kind!r}")
    return X, v


def gaps(X: np.ndarray, L: int) -> np.ndarray:
    """前車との空きセル数 d_i = X_{i+1} − X_i − 1（最後尾の前車は X_0 + L）。"""
    ahead = np.concatenate([X[:, 1:], X[:, :1] + L], axis=1)
    return ahead - X - 1


def step(X: np.ndarray, v: np.ndarray, L: int, v_max: int, p: float, p0: float,
         rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """並列更新 1 ステップ。減速確率は更新前の速度で決める（VDR。p0 = p なら NaSch）。"""
    d = gaps(X, L)
    p_brake = np.where(v == 0, p0, p)
    v = np.minimum(np.minimum(v + 1, v_max), d)
    v = np.where(rng.random(v.shape) < p_brake, np.maximum(v - 1, 0), v)
    return X + v, v


def check_invariants(X: np.ndarray, L: int) -> None:
    """同じセルに 2 台いない・並び順が変わらない（空きが負にならない）。台数は配列形で固定。"""
    if np.any(gaps(X, L) < 0):
        raise AssertionError("cars overlap or overtook")


def longest_stopped_cluster(v: np.ndarray) -> np.ndarray:
    """車列（周期）で v=0 が連続する最大台数。(R, N) → (R,)。"""
    R, N = v.shape
    stopped = v == 0
    out = np.zeros(R, dtype=np.int64)
    for r in range(R):
        s = stopped[r]
        if s.all():
            out[r] = N
            continue
        if not s.any():
            continue
        # 停止していない車を先頭にして周期を切る
        s = np.roll(s, -int(np.argmin(s)))
        edges = np.diff(np.concatenate([[0], s.astype(np.int8), [0]]))
        out[r] = (np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)).max()
    return out


def simulate(L: int, N: int, inits, *, v_max: int = 5, p: float = 0.1, p0: float | None = None,
             burn: int, steps: int, rng: np.random.Generator, jam_every: int = 16,
             check: bool = True) -> Trajectory:
    """各ランを burn ステップ緩和させ、続く steps ステップの車列順の速度を記録する。"""
    p0 = p if p0 is None else p0
    inits = np.asarray(inits)
    R = len(inits)
    X, v = initial_state(R, L, N, inits, v_max)
    if check:
        check_invariants(X, L)
    total = burn + steps
    flow = np.empty((R, total))
    longest = np.empty((R, total // jam_every), dtype=np.int64)
    rec = np.empty((R, steps, N), dtype=np.int8)
    x0 = X.copy()
    for t in range(total):
        if t == burn:
            x0 = X.copy()
        X_new, v = step(X, v, L, v_max, p, p0, rng)
        if check:
            check_invariants(X_new, L)
            if not np.array_equal(X_new - X, v):
                raise AssertionError("recorded speed differs from displacement")
        X = X_new
        flow[:, t] = v.sum(axis=1) / L
        if t % jam_every == jam_every - 1:
            longest[:, t // jam_every] = longest_stopped_cluster(v)
        if t >= burn:
            rec[:, t - burn] = v
    return Trajectory(v=rec, x0=x0, flow=flow, longest_jam=longest, jam_every=jam_every, init=inits)
