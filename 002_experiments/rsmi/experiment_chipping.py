"""003：チッピング・凝集模型の STEP 1〜4（experiment.py に相当）。各 STEP はログを表示しながら結果を返す。"""

from __future__ import annotations

import csv
import dataclasses
import math
import os
import time
from dataclasses import dataclass, field

import numpy as np
import torch

from .chipping import (
    HAVE_NUMBA,
    coalescence_time,
    correlation_function,
    integrated_autocorrelation_time,
    mass_distribution,
    simulate_chipping,
)
from .config import LOG2, ChippingSettings
from .dataset import FeatureStandardizer, Geometry1D, extract_v_e_pairs_1d, transform_inputs
from .model import CoarseGrainer, align_ordinal, align_sign, ordinal_bias_init
from .training import TrainingHistory, evaluate_infonce, train_rsmi


def _w_key(w: float) -> int:
    return int(round(w * 1_000_000))


def make_rng(seed: int, w: float, tag: int, L: int = 0) -> np.random.Generator:
    """(seed, w, 用途, L) ごとに独立な乱数列。w グリッドを変えても各 w の結果は変わらない。"""
    return np.random.default_rng([seed, _w_key(w), tag, L])


def condensate_mi_bound(L: int, block_size: int, buffer_width: int) -> float:
    """強凝縮極限（全質量が 1 サイト）での I(V:E) の厳密値（設計書 §8.2）。"""
    def h2(p):
        return 0.0 if p <= 0 or p >= 1 else -p * math.log(p) - (1 - p) * math.log(1 - p)
    inner = block_size + 2 * buffer_width
    return h2(block_size / L) - (inner / L) * h2(block_size / inner)


# =============================================================================
# STEP 1：非平衡定常状態のサンプリング（キャッシュ付き）+ 定常性チェック
# =============================================================================
@dataclass
class SimulationStats:
    w: float
    L: int
    p_m: np.ndarray              # p(m), m = 0..L
    p0: float
    max_frac: float              # ⟨max m⟩ / L
    corr: np.ndarray             # C(r), r = 0..L/2
    tau_int_sweeps: float        # max m の積分自己相関時間（スイープ）
    halves_ok: bool              # 保存期間の前半・後半で観測量が一致したか
    merge_ok: bool | None        # 2 初期条件からの合流チェック（w > 0.3 のみ）
    burn_in: dict = field(default_factory=dict)  # 合流チェック用の時系列


def _cache_file(cache_dir: str, L: int, w: float, seed: int) -> str:
    return os.path.join(cache_dir, f"chipping_L{L}_w{w:.3f}_seed{seed}.npz")


def _mean_se(x: np.ndarray) -> tuple[float, float]:
    x = np.asarray(x, dtype=float)
    se = float(x.std(ddof=1) / math.sqrt(len(x))) if len(x) > 1 else 0.0
    return float(x.mean()), se


def _agree(a: np.ndarray, b: np.ndarray, n_sigma: float = 3.0, abs_tol: float = 0.0) -> bool:
    mean_a, se_a = _mean_se(a)
    mean_b, se_b = _mean_se(b)
    return abs(mean_a - mean_b) <= n_sigma * math.hypot(se_a, se_b) + abs_tol


def step1_simulate(
    settings: ChippingSettings, w: float, seed: int, cache_dir: str | None,
    use_cache: bool = True, verbose: bool = True,
) -> tuple[np.ndarray, SimulationStats]:
    """w での定常配位 (n_samples, L) と観測量・定常性チェックの結果を返す。"""
    L, R = settings.L, settings.n_chains
    n_burn = settings.n_burn_in(w)
    n_per_chain = math.ceil(settings.n_samples / R)
    meta = np.array([L, settings.rho, R, n_burn, n_per_chain, settings.n_thin,
                     settings.n_condensate_chains], dtype=float)
    path = _cache_file(cache_dir, L, w, seed) if cache_dir else None

    data = None
    if use_cache and path and os.path.exists(path):
        loaded = np.load(path)
        if loaded["meta"].shape == meta.shape and np.allclose(loaded["meta"], meta):
            data = {k: loaded[k] for k in loaded.files}
            if verbose:
                print(f"    w={w:.3f}: loaded cache {path}")
        elif verbose:
            print(f"    w={w:.3f}: cache {path} has different settings -> regenerate")

    if data is None:
        start = time.time()
        rng = make_rng(seed, w, 0, L)
        n_trace = 40
        configs, details = simulate_chipping(
            L, w, settings.rho, R, n_burn, n_per_chain, settings.n_thin, rng,
            init="uniform", n_trace=n_trace, return_details=True)
        data = dict(meta=meta, configs=configs,
                    burn_t=details["burn_in_times"], burn_p0=details["burn_in_p0"],
                    burn_max=details["burn_in_max_frac"],
                    final_p0=details["final_p0"], final_max=details["final_max_frac"],
                    sample_max=details["sample_max_frac"])
        if w > settings.w_burn_threshold and settings.n_condensate_chains > 0:
            # 対照：上からの緩和（1 サイトに全質量を集中させた初期状態）
            _, cond = simulate_chipping(
                L, w, settings.rho, settings.n_condensate_chains, n_burn, 0, settings.n_thin,
                make_rng(seed, w, 1, L), init="condensate", n_trace=n_trace, return_details=True)
            data.update(cond_t=cond["burn_in_times"], cond_p0=cond["burn_in_p0"],
                        cond_max=cond["burn_in_max_frac"],
                        cond_final_p0=cond["final_p0"], cond_final_max=cond["final_max_frac"])
        if verbose:
            backend = "numba" if HAVE_NUMBA else "numpy"
            print(f"    w={w:.3f}: simulated {len(configs)} configs, burn-in {n_burn} sweeps "
                  f"({time.time() - start:.1f}s, {backend})")
        if path:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            np.savez_compressed(path, **data)

    configs = data["configs"].astype(np.int32)
    T = n_per_chain
    per_sample = configs.reshape(T, R, L)

    # 後半 2 区間の一致（保存期間の前半 vs 後半、チェーンごとの平均を比較）
    half = T // 2
    if half >= 1:
        p0_series = (per_sample == 0).mean(axis=2)
        max_series = per_sample.max(axis=2) / L
        halves_ok = (_agree(p0_series[:half].mean(0), p0_series[half:].mean(0), abs_tol=0.005)
                     and _agree(max_series[:half].mean(0), max_series[half:].mean(0), abs_tol=0.01))
    else:
        halves_ok = True

    merge_ok = None
    if "cond_final_max" in data:
        merge_ok = (_agree(data["final_max"], data["cond_final_max"], abs_tol=0.01)
                    and _agree(data["final_p0"], data["cond_final_p0"], abs_tol=0.005))

    tau_samples = integrated_autocorrelation_time(data["sample_max"].T)
    stats = SimulationStats(
        w=w, L=L,
        p_m=mass_distribution(configs, m_max=L),
        p0=float(np.mean(configs == 0)),
        max_frac=float(configs.max(axis=1).mean() / L),
        corr=correlation_function(configs, settings.rho),
        tau_int_sweeps=tau_samples * settings.n_thin,
        halves_ok=halves_ok, merge_ok=merge_ok,
        burn_in={k: data[k] for k in ("burn_t", "burn_p0", "burn_max", "cond_t", "cond_p0",
                                      "cond_max") if k in data},
    )
    if verbose:
        merge_str = "" if merge_ok is None else f"  merge(uniform vs condensate)={'OK' if merge_ok else 'NG'}"
        print(f"      p(0)={stats.p0:.3f}  p(1)={stats.p_m[1]:.3f}  <max m>/L={stats.max_frac:.3f}  "
              f"tau_int(max m)={stats.tau_int_sweeps:.0f} sweeps (n_thin={settings.n_thin})  "
              f"halves={'OK' if halves_ok else 'NG'}{merge_str}")
        if not halves_ok or merge_ok is False:
            print(f"      WARNING: w={w:.3f} may not be relaxed to the steady state "
                  f"(tau_coal ~ {coalescence_time(L, w):.0f} sweeps, burn-in {n_burn}). "
                  "Increase n_burn_in.")
        if tau_samples > 0.75:  # n_thin ≥ 2 τ_int ⇔ τ_int(サンプル単位) ≈ 0.5
            print(f"      note: n_thin={settings.n_thin} < 2 tau_int; consecutive samples are correlated")
    return configs, stats


# =============================================================================
# STEP 2：(V, B, E) の切り出し + 前処理
# =============================================================================
@dataclass
class Dataset:
    V_train: torch.Tensor
    E_train: torch.Tensor
    V_test: torch.Tensor
    E_test: torch.Tensor
    V_val: torch.Tensor
    E_val: torch.Tensor
    geom: Geometry1D


def _transform_v(V: np.ndarray, kind: str, rho: float) -> np.ndarray:
    if kind == "linear":
        return transform_inputs(V, "linear", scale=rho, shift=rho)  # (m − ρ)/ρ
    return transform_inputs(V, kind)


def step2_make_dataset(configs: np.ndarray, settings: ChippingSettings,
                       rng: np.random.Generator, reflect: bool = False) -> Dataset:
    """
    学習 / 検証 / テストを配位単位で分ける（同じ配位の窓が複数に入らないように）。
    さらに、同じチェーンの時間的に近い配位どうしも似ているので、チェーン単位で分ける。
    配位の並びは (サンプル時刻, チェーン) なので、末尾側のチェーンをテスト、その手前を検証に回す。
    検証データは固定フィルタ評価で critic の早期打ち切り（過学習対策）にだけ使う。
    """
    geom = Geometry1D(settings.L, settings.block_size, settings.buffer_width, settings.env_width)
    R = settings.n_chains
    chains = np.arange(len(configs)) % R
    n_test = max(1, int(round(settings.test_fraction * R)))
    n_val = max(1, int(round(settings.val_fraction * R)))
    if n_test + n_val >= R:
        raise ValueError(f"too few chains ({R}) for train/val/test split")
    split = np.where(chains >= R - n_test, 2, np.where(chains >= R - n_test - n_val, 1, 0))

    def transform_e(E):
        if settings.e_transform == "linear":
            return transform_inputs(E, "linear", scale=settings.rho, shift=settings.rho)
        return transform_inputs(E, settings.e_transform)

    parts = []
    for k in range(3):
        V, E = extract_v_e_pairs_1d(configs[split == k], geom, settings.n_windows, rng, reflect)
        parts.append((_transform_v(V, settings.v_transform, settings.rho), transform_e(E)))
    standardizer = FeatureStandardizer().fit(parts[0][1])
    tensors = [(torch.from_numpy(V), torch.from_numpy(standardizer.transform(E))) for V, E in parts]
    (V_tr, E_tr), (V_va, E_va), (V_te, E_te) = tensors
    return Dataset(V_tr, E_tr, V_te, E_te, V_va, E_va, geom)


# =============================================================================
# STEP 3：RSMI-NE（フィルタ学習 + 保守的評価）
# =============================================================================
def _critic_kwargs(settings: ChippingSettings) -> dict | None:
    return dict(embed_dim=8, hidden_h=32, hidden_e=32) if settings.paper_arch else None


def is_integer_h(settings: ChippingSettings) -> bool:
    if settings.h_type not in ("binary", "integer"):
        raise ValueError(f"unknown h_type: {settings.h_type}")
    return settings.h_type == "integer"


def _h_kwargs(settings: ChippingSettings, n_v: int) -> dict:
    """h の種類に応じた train_rsmi / CoarseGrainer の引数（binary なら空）。"""
    if not is_integer_h(settings):
        return {}
    if settings.n_h != 1:
        raise ValueError("h_type='integer' supports only n_h=1")
    h_max = settings.h_max if settings.h_max is not None else int(round(settings.rho * settings.L))
    center = settings.rho * n_v  # ⟨Σ_V m⟩
    # critic への入力 (h − ρL_V)/(ρL_V) は V 内の平均質量の相対ずれ
    return dict(n_levels=h_max + 1, level_offset=center, level_scale=center,
                ordinal_form=settings.ordinal_form)


def _initial_bias(settings: ChippingSettings, n_v: int, curvature: float = 1.0):
    """b の初期値。integer では h ≈ ρL_V + (λ·v)/curvature となる二次の β_k（ordinal_bias_init）。"""
    if not is_integer_h(settings):
        return 0.0
    kw = _h_kwargs(settings, n_v)
    return ordinal_bias_init(kw["n_levels"], kw["level_offset"], curvature, settings.ordinal_form)


def _v_to_mass(V: torch.Tensor, settings: ChippingSettings) -> torch.Tensor:
    if settings.v_transform == "linear":
        return V * settings.rho + settings.rho
    return torch.expm1(V)


@torch.no_grad()
def h_mass_correlation(weights, bias, data: Dataset, settings: ChippingSettings) -> float:
    """テストデータ上の corr(E[h|v], Σ_V m)。h が V 内の総質量をどれだけ追うかの指標。"""
    coarse_grainer = CoarseGrainer(data.geom.n_v, weights, use_bias=True, init_bias=bias,
                                   n_h=settings.n_h, **_h_kwargs(settings, data.geom.n_v))
    V = data.V_test
    if coarse_grainer.is_ordinal:
        mean_h = coarse_grainer.expected_level(V)
    else:
        logits = coarse_grainer.logits(V)
        mean_h = 2.0 * torch.sigmoid(logits if logits.ndim == 1 else logits[:, 0]) - 1.0
    mass = _v_to_mass(V, settings).sum(dim=1)
    if mean_h.std() == 0 or mass.std() == 0:
        return float("nan")
    return float(torch.corrcoef(torch.stack([mean_h, mass]))[0, 1])


def _batch_size(settings: ChippingSettings, n: int) -> int:
    return min(settings.batch_size, n)


def train_filter(data: Dataset, settings: ChippingSettings, seed: int,
                 device: str | None = None, log_every: int = 0):
    """Λ・b・critic を同時に学習する。戻り値 (Λ, b, history, I_soft)。"""
    K = _batch_size(settings, len(data.V_train))
    steps_per_epoch = max(1, len(data.V_train) // K)
    # 温度が ε_min に下がりきるまでは収束判定をしない
    anneal_steps = math.ceil(math.log(settings.temperature_start / settings.temperature_end)
                             / settings.temperature_decay_rate)
    coarse_grainer, _, history = train_rsmi(
        data.V_train, data.E_train, settings.max_epochs * steps_per_epoch, K,
        learn_filter=True, lr_critic=settings.lr, lr_filter=settings.lr,
        temperature_schedule="paper", temperature_start=settings.temperature_start,
        temperature_end=settings.temperature_end,
        temperature_decay_rate=settings.temperature_decay_rate,
        use_bias=True, init_bias=_initial_bias(settings, data.geom.n_v),
        init_scale=0.5 / math.sqrt(data.geom.n_v),
        critic_kwargs=_critic_kwargs(settings), ema_alpha=settings.ema_alpha,
        seed=seed, log_every=log_every, device=device, n_h=settings.n_h,
        steps_per_epoch=steps_per_epoch, convergence_tol=settings.convergence_tol,
        min_steps=anneal_steps + steps_per_epoch, **_h_kwargs(settings, data.geom.n_v),
    )
    weights = coarse_grainer.filter_weights.detach().cpu().numpy().copy()
    bias = coarse_grainer.bias.detach().cpu().numpy().copy()
    bias = float(bias) if bias.ndim == 0 else bias
    n_tail = max(1, len(history.i_nce_ema) // 10)
    i_soft = float(np.mean(history.i_nce_ema[-n_tail:]))
    return weights, bias, history, i_soft


def evaluate_fixed_filter(weights, bias, data: Dataset, settings: ChippingSettings, seed: int,
                          device: str | None = None) -> tuple[float, float]:
    """
    (Λ, b) を両方固定し、ハードな h で critic を新規に学習してテストデータで I_NCE を測る。
    critic は検証データ上の I_NCE が最大になった時点のものを使う（テストデータは選択に使わない）。
    """
    K = _batch_size(settings, len(data.V_train))
    coarse_grainer, critic, _ = train_rsmi(
        data.V_train, data.E_train, settings.eval_steps, K,
        learn_filter=False, init_weights=weights, use_bias=True, init_bias=bias,
        lr_critic=settings.lr, critic_kwargs=_critic_kwargs(settings), seed=seed,
        log_every=0, device=device, n_h=settings.n_h,
        validation=(data.V_val, data.E_val), validate_every=settings.validate_every,
        **_h_kwargs(settings, data.geom.n_v),
    )
    K_test = _batch_size(settings, len(data.V_test))
    return evaluate_infonce(coarse_grainer, critic, data.V_test, data.E_test, K_test)


def filter_uniformity(weights: np.ndarray) -> tuple[float, float]:
    """uniformity = |Σλ| / Σ|λ|（1 = 全成分同符号）と変動係数 std(λ)/|mean(λ)|。"""
    w = np.asarray(weights, dtype=float)
    if w.ndim == 2:
        w = w[:, 0]
    total_abs = np.abs(w).sum()
    uniformity = float(abs(w.sum()) / total_abs) if total_abs > 0 else 0.0
    mean = abs(w.mean())
    cv = float(w.std() / mean) if mean > 0 else math.inf
    return uniformity, cv


@dataclass
class WResult:
    w: float
    i_soft: list[float]
    i_hard: list[float]
    i_hard_err: list[float]
    weights: list[np.ndarray]
    biases: list
    histories: list[TrainingHistory]
    stats: SimulationStats
    h_type: str = "binary"
    h_corr: list[float] = field(default_factory=list)  # corr(E[h|v], Σ_V m)（テストデータ）

    @property
    def best(self) -> int:
        return int(np.argmax(self.i_hard))

    def row(self) -> dict:
        best = self.best
        uniformity, cv = filter_uniformity(self.weights[best])
        i_hard = np.array(self.i_hard)
        sem = float(i_hard.std(ddof=1) / math.sqrt(len(i_hard))) if len(i_hard) > 1 else 0.0
        weights = np.asarray(self.weights[best])
        # integer では β_k（ベクトル）の 1 成分に意味はないので bias 列は nan
        bias = float("nan") if self.h_type == "integer" else float(np.ravel(self.biases[best])[0])
        return dict(
            w=self.w, I_soft_max=max(self.i_soft), I_hard_max=float(i_hard.max()),
            I_hard_max_err=self.i_hard_err[best], I_hard_mean=float(i_hard.mean()), I_hard_sem=sem,
            bias=bias, uniformity=uniformity, cv=cv,
            h_type=self.h_type,
            h_corr=self.h_corr[best] if self.h_corr else float("nan"),
            p0=self.stats.p0, max_frac=self.stats.max_frac,
            tau_int_sweeps=self.stats.tau_int_sweeps, halves_ok=self.stats.halves_ok,
            merge_ok=self.stats.merge_ok,
            weights=" ".join(f"{x:.4f}" for x in np.ravel(weights)),
        )


def run_rsmi_at_w(w: float, configs: np.ndarray, stats: SimulationStats,
                  settings: ChippingSettings, seed: int, device: str | None = None,
                  n_seeds: int | None = None, verbose: bool = True) -> tuple[WResult, Dataset]:
    """1 つの w で n_seeds 本の独立学習を行い、I_soft・I_hard とフィルタを集める。"""
    n_seeds = settings.n_seeds if n_seeds is None else n_seeds
    data = step2_make_dataset(configs, settings, make_rng(seed, w, 2, settings.L))
    result = WResult(w, [], [], [], [], [], [], stats, h_type=settings.h_type)
    integer_h = is_integer_h(settings)
    for k in range(n_seeds):
        start = time.time()
        train_seed = seed * 1000 + k
        weights, bias, history, i_soft = train_filter(data, settings, train_seed, device)
        if integer_h:
            weights, bias = align_ordinal(weights, bias, _h_kwargs(settings, data.geom.n_v)["n_levels"],
                                          settings.ordinal_form)
        else:
            weights, bias = align_sign(weights, bias)
        i_hard, i_err = evaluate_fixed_filter(weights, bias, data, settings, train_seed + 500, device)
        h_corr = h_mass_correlation(weights, bias, data, settings)
        result.i_soft.append(i_soft)
        result.i_hard.append(i_hard)
        result.i_hard_err.append(i_err)
        result.weights.append(weights)
        result.biases.append(bias)
        result.histories.append(history)
        result.h_corr.append(h_corr)
        if verbose:
            normalized = np.round(np.ravel(weights) / np.abs(weights).max(), 2)
            bias_str = "" if integer_h else f"b={np.round(bias, 2)}  "
            print(f"      seed {k}: I_soft={i_soft:.4f}  I_hard={i_hard:.4f}±{i_err:.4f} nats  "
                  f"{bias_str}corr(h,sum m)={h_corr:.3f}  lambda/max={normalized}  "
                  f"steps={len(history.i_nce)}{' (converged)' if history.converged else ''}  "
                  f"({time.time() - start:.0f}s)")
    return result, data


def step3_scan_w(settings: ChippingSettings, seed: int, cache_dir: str | None,
                 use_cache: bool = True, device: str | None = None,
                 n_seeds: int | None = None, w_grid=None, verbose: bool = True,
                 keep_data_for=()) -> tuple[list[WResult], dict[float, Dataset]]:
    """w スキャン。keep_data_for に含まれる w のデータセットは対照フィルタ比較用に返す。"""
    results, kept = [], {}
    for w in (settings.w_grid if w_grid is None else w_grid):
        if verbose:
            print(f"\n  --- w = {w:.3f} ---")
        configs, stats = step1_simulate(settings, w, seed, cache_dir, use_cache, verbose)
        result, data = run_rsmi_at_w(w, configs, stats, settings, seed, device, n_seeds, verbose)
        results.append(result)
        if verbose:
            row = result.row()
            print(f"    => I_hard max={row['I_hard_max']:.4f}  mean={row['I_hard_mean']:.4f}"
                  f"±{row['I_hard_sem']:.4f}  I_soft max={row['I_soft_max']:.4f} nats  "
                  f"uniformity={row['uniformity']:.3f}")
        if any(abs(w - x) < 1e-9 for x in keep_data_for):
            kept[w] = data
    return results, kept


def save_results_csv(results: list[WResult], path: str) -> None:
    rows = [r.row() for r in results]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


# =============================================================================
# STEP 4：対照フィルタとの比較（閾値 b だけを学習 → 同じ保守的方式で評価）
# =============================================================================
def make_control_filters(n_v: int, seed: int, scale: float = 4.0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed + 7)
    filters = {
        "mass averaging": scale * np.ones(n_v),
        "decimation": scale * np.eye(n_v)[0],
        "alternating": scale * np.array([(-1.0) ** i for i in range(n_v)]),
    }
    for k in range(2):
        r = rng.normal(size=n_v)
        filters[f"random #{k + 1}"] = scale * r / np.abs(r).max()
    return filters


def _initial_threshold(weights: np.ndarray, V: torch.Tensor) -> float:
    """中央値とその次の値の中点に閾値を置く b の初期値（学習の出発点）。"""
    z = (V.numpy() @ weights).astype(float)
    median = float(np.median(z))
    above = z[z > median + 1e-9]
    upper = float(above.min()) if len(above) else median + 1.0
    return -0.5 * (median + upper)


def step4_compare_controls(result: WResult, data: Dataset, settings: ChippingSettings,
                           seed: int, device: str | None = None,
                           verbose: bool = True) -> dict[str, tuple[float, float, float]]:
    """
    戻り値 {名前: (I_hard, 誤差, b*)}。学習フィルタは STEP 3 の best seed の値を使う。
    integer では閾値の代わりに β_k を学習し（初期値は h ≈ Σ_V m となる二次形）、b* は nan。
    """
    best = result.best
    integer_h = is_integer_h(settings)
    n_v = data.geom.n_v
    learned_b = float("nan") if integer_h else float(np.ravel(result.biases[best])[0])
    out = {"learned (RSMI)": (result.i_hard[best], result.i_hard_err[best], learned_b)}
    single = dataclasses.replace(settings, n_h=1)
    K = _batch_size(settings, len(data.V_train))
    steps_per_epoch = max(1, len(data.V_train) // K)
    for name, weights in make_control_filters(n_v, seed).items():
        if integer_h:
            b0 = _initial_bias(settings, n_v, curvature=float(np.abs(weights).mean()))
        else:
            b0 = _initial_threshold(weights, data.V_train)
        coarse_grainer, _, _ = train_rsmi(
            data.V_train, data.E_train, settings.max_epochs * steps_per_epoch, K,
            learn_filter=False, init_weights=weights, use_bias=True, init_bias=b0,
            learn_bias=True, lr_critic=settings.lr, lr_bias=settings.control_bias_lr,
            temperature_schedule="paper", temperature_start=settings.temperature_start,
            temperature_end=settings.temperature_end,
            temperature_decay_rate=settings.temperature_decay_rate,
            critic_kwargs=_critic_kwargs(settings), seed=seed, log_every=0, device=device,
            steps_per_epoch=steps_per_epoch, convergence_tol=settings.convergence_tol,
            min_steps=4 * steps_per_epoch, **_h_kwargs(single, n_v),
        )
        if integer_h:
            b_star = coarse_grainer.bias.detach().cpu().numpy().copy()
        else:
            b_star = float(coarse_grainer.bias.item())
        mean, err = evaluate_fixed_filter(weights, b_star, data, single, seed + 500, device)
        out[name] = (mean, err, float("nan") if integer_h else b_star)
    if verbose:
        learned = "offsets beta" if integer_h else "threshold b*"
        print(f"    controls at w={result.w:.3f} (lambda fixed, {learned} learned, fresh critic, test data):")
        for name, (mean, err, b) in out.items():
            b_str = "" if integer_h else f"  b*={b:.2f}"
            print(f"      {name:16s} I_hard = {mean:.4f} ± {err:.4f} nats  "
                  f"({mean / LOG2:.3f} bits){b_str}")
    return out


# =============================================================================
# アブレーション A1〜A6
# =============================================================================
def ablation_variants(name: str, settings: ChippingSettings) -> dict[str, ChippingSettings]:
    rep = dataclasses.replace
    if name == "A1":
        variants = {f"L_B={b}": rep(settings, buffer_width=b) for b in (2, 4, 8, 16)}
    elif name == "A2":
        variants = {f"L_V={v}": rep(settings, block_size=v) for v in (4, 8, 16, 32, 64)}
    elif name == "A3":
        n_h_values = (1, 2)
        if is_integer_h(settings):
            print("    skip |H|=2: h_type='integer' supports only one component")
            n_h_values = (1,)
        variants = {f"|H|={k}": rep(settings, n_h=k) for k in n_h_values}
    elif name == "A4":
        variants = {f"V:{v} / E:{e}": rep(settings, v_transform=v, e_transform=e)
                    for v, e in (("linear", "linear"), ("linear", "log1p"), ("log1p", "log1p"))}
    elif name == "A5":
        variants = {"E = rest of system": rep(settings, env_width=None),
                    "E = shell (env_width=16)": rep(settings, env_width=16)}
    elif name == "A6":
        variants = {}
        for factor in (0.5, 1.0, 2.0):
            L = int(settings.L * factor)
            scale = factor ** 2  # 緩和時間 ∝ L²
            variants[f"L={L}"] = rep(settings, L=L,
                                     n_burn_in_low=int(settings.n_burn_in_low * scale),
                                     n_burn_in_high=int(settings.n_burn_in_high * scale))
    elif name == "A7":
        variants = {"h: binary (+-1)": rep(settings, h_type="binary"),
                    "h: integer (0..M)": rep(settings, h_type="integer", n_h=1)}
    else:
        raise ValueError(f"unknown ablation: {name}")

    valid = {}
    for label, s in variants.items():
        n_e = s.L - s.block_size - 2 * s.buffer_width if s.env_width is None else 2 * s.env_width
        if n_e < 1 or s.block_size + 2 * s.buffer_width + (0 if s.env_width is None else n_e) > s.L:
            print(f"    skip {label}: window does not fit into L={s.L}")
            continue
        valid[label] = s
    return valid


def run_ablation(name: str, settings: ChippingSettings, seed: int, cache_dir: str | None,
                 use_cache: bool = True, device: str | None = None) -> dict[str, list[WResult]]:
    print(f"\n[Ablation {name}] w = {[round(float(w), 3) for w in settings.ablation_w_grid]}, "
          f"{settings.ablation_n_seeds} seed(s) per point")
    out = {}
    for label, variant in ablation_variants(name, settings).items():
        print(f"  variant {label}")
        results, _ = step3_scan_w(variant, seed, cache_dir, use_cache, device,
                                  n_seeds=settings.ablation_n_seeds,
                                  w_grid=settings.ablation_w_grid, verbose=False)
        for r in results:
            row = r.row()
            print(f"    w={r.w:.3f}: I_hard max={row['I_hard_max']:.4f}  I_soft max={row['I_soft_max']:.4f}  "
                  f"uniformity={row['uniformity']:.3f}")
        out[label] = results
    return out
