"""1 次元チッピング・凝集模型（論文 Eq. 23–24）のモンテカルロ・シミュレータ（ising.py に相当）。

周期境界の格子 i = 0..L-1 に非負整数の質量 m_i（総質量 ρL は保存）。
ランダム逐次更新の 1 試行:
    サイト i を一様に選ぶ → 確率 1/(1+w) でチッピング（m_i > 0 なら質量 1 を隣へ）、
                            確率 w/(1+w) で凝集（m_i の全質量を隣へ）
    → 移動先は左右どちらか一方を等確率で選ぶ
1 スイープ = L 試行。

乱数は numpy の Generator から 64 ビットの生の乱数（1 試行に 1 個）をまとめて作り、
numba 版・numpy 版のどちらの内側ループも同じ規則で解読する。したがって両者は
同じシードから完全に同じ軌跡を作る（numba が無い環境でも結果が変わらない）。
"""

from __future__ import annotations

import math
import time
import warnings

import numpy as np

try:
    from numba import njit
    HAVE_NUMBA = True
except ImportError:  # pragma: no cover - numba が無い環境用
    HAVE_NUMBA = False

# 1 回にまとめて生成する乱数の個数（メモリ 8 B × この数）
_CHUNK_RANDOM_NUMBERS = 1 << 22
_OP_BITS = 31
_OP_SCALE = float(1 << _OP_BITS)


def w_c(rho: float = 1.0) -> float:
    """密度 ρ での転移点 w_c = 1 / ((1+ρ)^2 − 1)（ρ=1 で 1/3）。"""
    return 1.0 / ((1.0 + rho) ** 2 - 1.0)


def rho_c(w: float) -> float:
    """凝集率 w での臨界密度 ρ_c(w) = sqrt(1/w + 1) − 1（本設計の率の規約）。"""
    return math.inf if w <= 0 else math.sqrt(1.0 / w + 1.0) - 1.0


def coalescence_time(L: int, w: float) -> float:
    """距離 L/2 の 2 個の凝縮体が合体するまでの平均スイープ数 τ_coal ≈ (L²/8)(1+w)/w。"""
    return math.inf if w <= 0 else (L * L / 8.0) * (1.0 + w) / w


# =============================================================================
# 初期状態
# =============================================================================
def make_initial_state(L: int, rho: float, R: int, kind: str,
                       rng: np.random.Generator) -> np.ndarray:
    """
    総質量 M = round(ρL) の初期状態を R 本ぶん作る。戻り値 (R, L) int32。

      uniform    : 各サイトに M // L、余りはランダムに選んだ別々のサイトに 1 ずつ
      condensate : ランダムに選んだ 1 サイトに M をすべて集中
      random     : M 個の単位質量を一様ランダムなサイトへ（多項分布）
    """
    total = int(round(rho * L))
    m = np.zeros((R, L), dtype=np.int32)
    if kind == "uniform":
        m[:] = total // L
        remainder = total - (total // L) * L
        for r in range(R):
            if remainder:
                m[r, rng.choice(L, size=remainder, replace=False)] += 1
    elif kind == "condensate":
        m[np.arange(R), rng.integers(0, L, size=R)] = total
    elif kind == "random":
        m[:] = rng.multinomial(total, np.full(L, 1.0 / L), size=R)
    else:
        raise ValueError(f"unknown initial state: {kind}")
    return m


# =============================================================================
# 時間発展
# =============================================================================
def _aggregation_thresholds(w, R: int) -> np.ndarray:
    """凝集を選ぶ確率 w/(1+w) を、31 ビット乱数と比べる整数の閾値に直す。"""
    w_arr = np.broadcast_to(np.asarray(w, dtype=float), (R,))
    if np.any(w_arr < 0):
        raise ValueError("w must be non-negative")
    p_agg = w_arr / (1.0 + w_arr)
    return np.floor(p_agg * _OP_SCALE).astype(np.int64)


def _advance_numpy(m: np.ndarray, raw: np.ndarray, thresholds: np.ndarray) -> None:
    """raw: (n_attempts, R) uint64。チェーン方向にベクトル化した参照実装。"""
    R, L = m.shape
    chains = np.arange(R)
    sites_all = ((raw >> np.uint64(32)) * np.uint64(L)) >> np.uint64(32)
    right_all = ((raw >> np.uint64(_OP_BITS)) & np.uint64(1)).astype(bool)
    op_all = (raw & np.uint64((1 << _OP_BITS) - 1)).astype(np.int64)
    for t in range(raw.shape[0]):
        site = sites_all[t].astype(np.int64)
        target = np.where(right_all[t], site + 1, site - 1) % L
        mass = m[chains, site]
        amount = np.where(op_all[t] < thresholds, mass, np.minimum(mass, 1))
        m[chains, site] -= amount
        m[chains, target] += amount


if HAVE_NUMBA:
    @njit(cache=True, nogil=True)
    def _advance_numba(m, raw, thresholds):  # pragma: no cover - numba でコンパイルされる
        n_attempts, R = raw.shape
        L = m.shape[1]
        op_mask = np.uint64((1 << 31) - 1)
        for t in range(n_attempts):
            for r in range(R):
                x = raw[t, r]
                site = np.int64(((x >> np.uint64(32)) * np.uint64(L)) >> np.uint64(32))
                if (x >> np.uint64(31)) & np.uint64(1):
                    target = site + 1
                    if target == L:
                        target = 0
                else:
                    target = site - 1
                    if target < 0:
                        target = L - 1
                mass = m[r, site]
                if mass == 0:
                    continue
                if np.int64(x & op_mask) < thresholds[r]:
                    amount = mass
                else:
                    amount = 1
                m[r, site] = mass - amount
                m[r, target] += amount


_warned_slow = False


def advance(
    m: np.ndarray,
    w: float | np.ndarray,
    n_attempts: int,
    rng: np.random.Generator,
    use_numba: bool | None = None,
) -> None:
    """
    (R, L) の状態 m をその場で n_attempts 試行だけ進める（1 スイープ = L 試行）。
    w はスカラー、またはチェーンごとの (R,) 配列。
    use_numba=None なら numba があれば使う（結果はどちらでも同じ）。
    """
    if m.ndim != 2 or m.dtype != np.int32:
        raise ValueError("m must be a (R, L) int32 array")
    R, L = m.shape
    thresholds = _aggregation_thresholds(w, R)
    if use_numba is None:
        use_numba = HAVE_NUMBA
    if use_numba and not HAVE_NUMBA:
        raise RuntimeError("numba is not installed")

    global _warned_slow
    if not use_numba and not _warned_slow and n_attempts * R > 50_000_000:
        warnings.warn("numba が見つからないため numpy 版で実行します（長いスイープでは非常に遅い）。"
                      " `pip install numba` を推奨します。", RuntimeWarning, stacklevel=2)
        _warned_slow = True

    chunk = max(1, _CHUNK_RANDOM_NUMBERS // R)
    done = 0
    while done < n_attempts:
        n = min(chunk, n_attempts - done)
        raw = rng.bit_generator.random_raw(n * R).reshape(n, R)
        if use_numba:
            _advance_numba(m, raw, thresholds)
        else:
            _advance_numpy(m, raw, thresholds)
        done += n


def run_trajectory(
    m0: np.ndarray,
    w: float | np.ndarray,
    record_times: np.ndarray,
    rng: np.random.Generator,
    use_numba: bool | None = None,
) -> np.ndarray:
    """
    初期状態 m0 (R, L) から時間発展させ、record_times（スイープ単位、単調非減少の整数）の
    各時刻の状態を記録する。戻り値 (len(record_times), R, L) int32。m0 は書き換えない。
    """
    times = np.asarray(record_times)
    if np.any(times < 0) or np.any(np.diff(times) < 0):
        raise ValueError("record_times must be non-negative and non-decreasing")
    m = np.array(m0, dtype=np.int32, copy=True)
    L = m.shape[1]
    out = np.empty((len(times),) + m.shape, dtype=np.int32)
    now = 0
    for k, t in enumerate(times):
        t = int(t)
        if t > now:
            advance(m, w, (t - now) * L, rng, use_numba)
            now = t
        out[k] = m
    return out


# =============================================================================
# 観測量
# =============================================================================
def mass_distribution(configs: np.ndarray, m_max: int | None = None) -> np.ndarray:
    """1 サイトの質量分布 p(m)（m = 0..m_max）。"""
    flat = np.asarray(configs).ravel()
    if m_max is None:
        m_max = int(flat.max())
    counts = np.bincount(flat, minlength=m_max + 1)[:m_max + 1]
    return counts / flat.size


def correlation_function(configs: np.ndarray, rho: float | None = None) -> np.ndarray:
    """C(r) = ⟨m_i m_{i+r}⟩ − ρ²（r = 0..L/2、FFT で全サイト平均）。"""
    x = np.asarray(configs, dtype=float)
    L = x.shape[1]
    if rho is None:
        rho = x.mean()
    f = np.fft.rfft(x, axis=1)
    corr = np.fft.irfft(f * np.conj(f), n=L, axis=1).mean(axis=0) / L
    return corr[:L // 2 + 1] - rho * rho


def integrated_autocorrelation_time(series: np.ndarray, c: float = 5.0) -> float:
    """
    (R, T) の時系列（チェーンごと）から積分自己相関時間 τ_int（サンプル間隔単位）を
    自動ウィンドウ法（Sokal）で求める。無相関なら 0.5。
    """
    x = np.asarray(series, dtype=float)
    x = x - x.mean(axis=1, keepdims=True)
    R, T = x.shape
    if T < 4 or np.allclose(x, 0):
        return 0.5
    f = np.fft.rfft(x, n=2 * T, axis=1)
    acf = np.fft.irfft(f * np.conj(f), axis=1)[:, :T].mean(axis=0)
    acf = acf / acf[0]
    tau = 0.5
    for lag in range(1, T):
        tau += acf[lag]
        if lag >= c * tau:
            break
    return float(max(tau, 0.5))


def summarize(configs: np.ndarray) -> dict[str, float]:
    """p(0), p(1), ⟨max m⟩/L を返す（ログ・チェック用）。"""
    L = configs.shape[1]
    return dict(
        p0=float(np.mean(configs == 0)),
        p1=float(np.mean(configs == 1)),
        max_frac=float(np.mean(configs.max(axis=1)) / L),
    )


# =============================================================================
# 学習用データ生成
# =============================================================================
def simulate_chipping(
    L: int, w: float, rho: float,
    n_chains: int,
    n_burn_in: int,
    n_samples_per_chain: int,
    n_thin: int,
    rng: np.random.Generator,
    init: str = "uniform",
    n_trace: int = 0,
    verbose: bool = False,
    return_details: bool = False,
):
    """
    R=n_chains 本の独立チェーンを n_burn_in スイープ緩和させたあと、n_thin スイープごとに
    n_samples_per_chain 枚ずつ配位を保存する。戻り値 (n_chains * n_samples_per_chain, L) int32
    （サンプル時刻が外側、チェーンが内側の順）。

    return_details=True のときは (configs, details) を返す。details には
      burn_in_times, burn_in_p0, burn_in_max_frac : burn-in 中の観測量（チェーン平均、n_trace 点）
      final_p0, final_max_frac                    : burn-in 終了時のチェーンごとの値 (R,)
      sample_max_frac                              : 保存した各配位の max m / L （(T, R)）
    が入る。
    """
    m = make_initial_state(L, rho, n_chains, init, rng)
    start = time.time()

    # burn-in（n_trace > 0 なら対数間隔で観測量を記録）
    if n_trace > 0 and n_burn_in > 0:
        checkpoints = np.unique(np.geomspace(1, n_burn_in, n_trace).astype(int))
    else:
        checkpoints = np.array([n_burn_in], dtype=int) if n_burn_in > 0 else np.array([], dtype=int)
    trace_t, trace_p0, trace_max = [], [], []
    now = 0
    for t in checkpoints:
        advance(m, w, int(t - now) * L, rng)
        now = int(t)
        trace_t.append(now)
        trace_p0.append(float(np.mean(m == 0)))
        trace_max.append(float(np.mean(m.max(axis=1)) / L))
    final_p0 = np.mean(m == 0, axis=1)
    final_max = m.max(axis=1) / L
    if verbose:
        print(f"      burn-in {n_burn_in} sweeps done ({time.time() - start:.1f}s)")

    samples = np.empty((n_samples_per_chain, n_chains, L), dtype=np.int32)
    for k in range(n_samples_per_chain):
        advance(m, w, n_thin * L, rng)
        samples[k] = m
    if verbose:
        print(f"      sampling {n_samples_per_chain} x {n_chains} configs done "
              f"({time.time() - start:.1f}s)")

    configs = samples.reshape(-1, L)
    if not return_details:
        return configs
    details = dict(
        burn_in_times=np.array(trace_t),
        burn_in_p0=np.array(trace_p0),
        burn_in_max_frac=np.array(trace_max),
        final_p0=final_p0,
        final_max_frac=final_max,
        sample_max_frac=samples.max(axis=2) / L,
    )
    return configs, details
