"""車列順の速度揺らぎの連動を測る（ex05_NaSch/exp_design.md §1「P1 追加」）。

記号は設計書に合わせる。u_i(t) = v_i(t) − (その時刻の全車平均)。r は車列での距離（台）で、
r = +k は k 台前（前車側）、r = −k は k 台後ろ。τ は時間差（ステップ）。

    C(r, τ) = <u_i(t) u_{i+r}(t+τ)> / <u_i(t)^2>

車列は周期、時間は折り返さない。ランごとの「和」を保存しておき、ランの部分集合
（ブートストラップ標本）に対して比を取り直せるようにする。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import fft as sfft


def deviation(v: np.ndarray) -> np.ndarray:
    """(R, T, N) の速度から各時刻の全車平均を引く。"""
    v = v.astype(np.float64)
    return v - v.mean(axis=2, keepdims=True)


def _spectrum(u: np.ndarray, tau_max: int) -> tuple[np.ndarray, int]:
    T = u.shape[1]
    nt = sfft.next_fast_len(T + tau_max, real=True)
    return sfft.rfft2(u, s=(nt, u.shape[2]), axes=(1, 2), workers=-1), nt


def _corr_from_power(power: np.ndarray, nt: int, N: int, tau_max: int) -> np.ndarray:
    full = sfft.irfft2(power, s=(nt, N), axes=(-2, -1), workers=-1)
    return full[..., :tau_max + 1, :]


def lag_sums(u: np.ndarray, tau_max: int) -> np.ndarray:
    """S[run, τ, r mod N] = Σ_t Σ_i u_i(t) u_{i+r}(t+τ)（t は 0..T−1−τ）。(R, τ_max+1, N)。"""
    F, nt = _spectrum(u, tau_max)
    return _corr_from_power(np.abs(F) ** 2, nt, u.shape[2], tau_max)


def pair_counts(T: int, N: int, tau_max: int) -> np.ndarray:
    """各 τ で和に入る (i, t) の組数 N (T − τ)。"""
    return N * (T - np.arange(tau_max + 1)).astype(np.float64)


def select_r(S: np.ndarray, r_max: int) -> np.ndarray:
    """周期添字の r を −r_max..r_max の順に並べ替える（最後の軸）。"""
    return S[..., np.arange(-r_max, r_max + 1) % S.shape[-1]]


def block_sums(u: np.ndarray, m: int) -> tuple[np.ndarray, np.ndarray]:
    """連続 m 台平均 U の二乗和と、時刻内並べ替え対照での期待値。どちらも (R,)。

    並べ替え対照：各時刻の N 個の値から m 個を非復元抽出した平均の分散は
    σ_t² (N − m) / [m (N − 1)]（σ_t² は時刻 t の母分散）。
    """
    N = u.shape[2]
    ext = np.concatenate([u, u[:, :, :m - 1]], axis=2)
    cs = np.concatenate([np.zeros(u.shape[:2] + (1,)), np.cumsum(ext, axis=2)], axis=2)
    U = (cs[:, :, m:m + N] - cs[:, :, :N]) / m
    num = (U ** 2).sum(axis=(1, 2))
    den = (u ** 2).sum(axis=(1, 2)) * (N - m) / (m * (N - 1))
    return num, den


def shuffle_within_time(v: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """各ラン・各時刻で、車の速度を車列内で無作為に並べ替える（目視の対照）。"""
    return rng.permuted(v, axis=-1)


def shuffle_cars(u: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """各ランで車の速度時系列を丸ごと車列位置へ割り当て直す（遅延相関の対照）。"""
    out = np.empty_like(u)
    for r in range(u.shape[0]):
        out[r] = u[r][:, rng.permutation(u.shape[2])]
    return out


def null_max(u: np.ndarray, tau_max: int, r_max: int, n_perm: int,
             rng: np.random.Generator) -> np.ndarray:
    """車並べ替え対照で、全ラン平均の C(r, τ) の探索域（r ≠ 0, 1 ≤ τ ≤ τ_max）最大値を n_perm 個。"""
    R, T, N = u.shape
    var = (u ** 2).sum() / (R * N * T)
    counts = pair_counts(T, N, tau_max)[:, None] * R
    mask = np.ones((tau_max + 1, 2 * r_max + 1), dtype=bool)
    mask[0] = False
    mask[:, r_max] = False
    out = np.empty(n_perm)
    for b in range(n_perm):
        F, nt = _spectrum(shuffle_cars(u, rng), tau_max)
        power = (np.abs(F) ** 2).sum(axis=0)
        C = select_r(_corr_from_power(power, nt, N, tau_max), r_max) / counts / var
        out[b] = C[mask].max()
    return out


@dataclass
class RunSums:
    """1 密度ぶんの、ラン単位の和。ランの部分集合から統計量を作り直せる。"""

    T: int
    N: int
    tau_max: int
    r_max: int
    ms: tuple[int, ...]
    S_eq: np.ndarray       # (R, N)：τ = 0 の全距離
    S_lag: np.ndarray      # (R, τ_max+1, 2 r_max+1)
    block_num: np.ndarray  # (R, len(ms))
    block_den: np.ndarray  # (R, len(ms))
    flow: np.ndarray       # (R,)：測定区間の平均流量
    extra: dict = field(default_factory=dict)

    @classmethod
    def from_velocity(cls, v: np.ndarray, flow: np.ndarray, *, tau_max: int, r_max: int,
                      ms=(4, 8, 16)) -> tuple["RunSums", np.ndarray]:
        u = deviation(v)
        R, T, N = u.shape
        if 2 * r_max + 1 > N:
            raise ValueError("r_max too large for N")
        S = lag_sums(u, tau_max)
        nums, dens = zip(*(block_sums(u, m) for m in ms))
        sums = cls(T=T, N=N, tau_max=tau_max, r_max=r_max, ms=tuple(ms), S_eq=S[:, 0, :].copy(),
                   S_lag=select_r(S, r_max), block_num=np.stack(nums, 1), block_den=np.stack(dens, 1),
                   flow=np.asarray(flow, dtype=np.float64))
        return sums, u

    @property
    def R(self) -> int:
        return len(self.flow)

    def stats(self, idx=None) -> dict:
        """ランの部分集合 idx（重複可）で集計した統計量。"""
        idx = np.arange(self.R) if idx is None else np.asarray(idx)
        n = len(idx)
        T, N, rm = self.T, self.N, self.r_max
        var = self.S_eq[idx, 0].sum() / (n * N * T)
        out = {"var": var, "flow": self.flow[idx].mean()}
        if var <= 0:  # 全車が常に同じ速度：相関は未定義
            out["defined"] = False
            return out
        out["defined"] = True
        out["C_eq"] = self.S_eq[idx].sum(0) / (n * N * T) / var
        out["B"] = self.block_num[idx].sum(0) / self.block_den[idx].sum(0)
        C = self.S_lag[idx].sum(0) / (n * pair_counts(T, N, self.tau_max)[:, None]) / var
        out["C_map"] = C  # (τ, r = −r_max..r_max)
        back = C[:, rm - np.arange(1, rm + 1)]  # 列 k−1 が r = −k
        fwd = C[:, rm + np.arange(1, rm + 1)]
        out["P_back"] = back[1:].max(0)
        out["P_fwd"] = fwd[1:].max(0)
        out["tau_back"] = back.argmax(0)  # τ = 0 を含めた最大位置
        out["tau_fwd"] = fwd.argmax(0)
        out["C_eq_k"] = back[0]
        out["L_back"] = out["P_back"].mean()
        out["excess_back"] = (out["P_back"] - back[0]).mean()
        out["asym"] = (out["P_back"] - out["P_fwd"]).mean()
        return out


SCALARS = ("flow", "var", "L_back", "excess_back", "asym")


def scalar_items(st: dict, ms) -> dict:
    items = {k: st[k] for k in SCALARS if k in st}
    if st.get("defined"):
        items.update({f"B{m}": st["B"][j] for j, m in enumerate(ms)})
    return items


def bootstrap(sums: RunSums, n_boot: int, rng: np.random.Generator,
              ref: RunSums | None = None) -> dict:
    """ラン単位の再標本化。ref を与えると (この密度 − ref) の差を再標本化する。

    戻り値は統計量名 → (n_boot,) または (n_boot, k) の配列。
    """
    draws: dict[str, list] = {}
    for _ in range(n_boot):
        st = sums.stats(rng.integers(sums.R, size=sums.R))
        if ref is not None:
            st_ref = ref.stats(rng.integers(ref.R, size=ref.R))
        if not st.get("defined") or (ref is not None and not st_ref.get("defined")):
            continue
        vals = scalar_items(st, sums.ms)
        vals.update({k: st[k] for k in ("P_back", "P_fwd", "C_eq_k", "tau_back")})
        if ref is None:
            vals["C_eq"] = st["C_eq"]
        else:
            ref_vals = scalar_items(st_ref, ref.ms)
            ref_vals.update({k: st_ref[k] for k in ("P_back", "P_fwd", "C_eq_k", "tau_back")})
            vals = {k: vals[k] - ref_vals[k] for k in vals if k != "tau_back"}
        for k, x in vals.items():
            draws.setdefault(k, []).append(x)
    return {k: np.asarray(x) for k, x in draws.items()}


def interval(x: np.ndarray, level: float = 0.95) -> tuple[np.ndarray, np.ndarray]:
    a = (1 - level) / 2
    return np.quantile(x, a, axis=0), np.quantile(x, 1 - a, axis=0)


def ridge(C_map: np.ndarray, threshold: float, direction: str = "back", k_min: int = 3) -> dict:
    """後方（または前方）各距離 k の時間差ピークを読み、尾根として連なる範囲を判定する。

    各 k で τ*_k = argmax_τ C(∓k, τ)。次の三つを満たすとき「分解された遅延ピーク」とする。
      ・ 0 < τ*_k < τ_max（等時刻が最大、または探索端なら遅延を特定しない）
      ・ ピーク値が並べ替え対照の閾値を超える
      ・ ピーク値が両端 C(∓k, 0), C(∓k, τ_max) の大きい方を閾値以上に上回る（平坦でない）
    k = 1 から連続して分解され、τ*_k が単調非減少である最大の K を K_ridge とし、
    K_ridge ≥ k_min かつ τ*_K > τ*_1 なら「k が大きいほど遅れて現れる尾根」と判定する。
    """
    tau_max = C_map.shape[0] - 1
    rm = (C_map.shape[1] - 1) // 2
    ks = np.arange(1, rm + 1)
    cols = rm - ks if direction == "back" else rm + ks
    prof = C_map[:, cols]
    tau_star = prof.argmax(0)
    peak = prof[tau_star, np.arange(rm)]
    prominence = peak - np.maximum(prof[0], prof[-1])
    resolved = (tau_star > 0) & (tau_star < tau_max) & (peak > threshold) & (prominence > threshold)
    K, prev = 0, 0
    for j in range(rm):
        if not resolved[j] or tau_star[j] < prev:
            break
        K, prev = j + 1, tau_star[j]
    detected = bool(K >= k_min and tau_star[K - 1] > tau_star[0])
    return {"tau_star": tau_star, "peak": peak, "prominence": prominence, "resolved": resolved,
            "K_ridge": K, "detected": detected}


def decay_length(C_eq: np.ndarray, lo: np.ndarray, N: int, min_points: int = 3,
                 min_r2: float = 0.9) -> dict | None:
    """等時刻相関の対照（−1/(N−1)）からの超過が、r = 1 から有意に正かつ単調減少する範囲で
    指数を当てはめる。範囲が短い・当てはまりが悪いときは None（長さを報告しない）。
    lo は C_eq のブートストラップ下側限界。"""
    null = -1.0 / (N - 1)
    excess = C_eq - null
    r_end = 0
    for r in range(1, N // 2):
        if lo[r] - null <= 0 or (r > 1 and excess[r] >= excess[r - 1]):
            break
        r_end = r
    if r_end < min_points:
        return None
    r = np.arange(1, r_end + 1)
    y = np.log(excess[r])
    slope, icpt = np.polyfit(r, y, 1)
    resid = y - (slope * r + icpt)
    r2 = 1 - (resid ** 2).sum() / ((y - y.mean()) ** 2).sum()
    if slope >= 0 or r2 < min_r2:
        return None
    return {"xi": float(-1 / slope), "r_range": [1, int(r_end)], "r2": float(r2)}
