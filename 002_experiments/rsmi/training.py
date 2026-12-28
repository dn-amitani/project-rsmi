"""難しさ②：InfoNCE を最大化してフィルタと critic を学習・評価する。"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from .model import CoarseGrainer, SeparableCritic


def infonce_loss(scores: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    点数行列の第 i 行は「h_i の本物の相手は e_1..e_N のどれか？」という N 択問題。
    正解は対角成分（ラベル i）なので、N クラス分類の交差エントロピーを使うと

        loss = log N - I_NCE

    となる。loss を最小化すること ＝ I_NCE（相互情報量の下界）を最大化すること。
    """
    batch_size = scores.shape[0]
    correct_labels = torch.arange(batch_size, device=scores.device)
    loss = F.cross_entropy(scores, correct_labels)
    i_nce = math.log(batch_size) - loss
    return loss, i_nce


def iterate_minibatches(n_samples: int, batch_size: int, generator: torch.Generator):
    """
    ミニバッチのインデックスを無限に返すジェネレータ。

    エポックごとにシャッフルし、1 つのミニバッチ内でサンプルが重複しないようにする
    （重複すると N 択クイズの正解が 2 つになってしまう）。
    """
    while True:
        order = torch.randperm(n_samples, generator=generator)
        for start in range(0, n_samples - batch_size + 1, batch_size):
            yield order[start:start + batch_size]


def gumbel_temperature(step: int, n_steps: int, start: float, end: float) -> float:
    """温度を start から end まで指数的に下げるスケジュール（"anneal"）。"""
    progress = step / max(1, n_steps - 1)  # 0 → 1
    return start * (end / start) ** progress


def gumbel_temperature_paper(step: int, eps_max: float, eps_min: float, rate: float) -> float:
    """論文 Eq. (B9) のスケジュール（"paper"）：ε_t = max(ε_min, ε_max · exp(-r t))。"""
    return max(eps_min, eps_max * math.exp(-rate * step))


def exponential_moving_average(x: np.ndarray, alpha: float) -> np.ndarray:
    """y_t = α x_t + (1 - α) y_{t-1}（y_0 = x_0）。I_NCE の平滑化（論文の「移動平均」）に使う。"""
    y = np.empty(len(x), dtype=float)
    for t, value in enumerate(x):
        y[t] = value if t == 0 else alpha * value + (1.0 - alpha) * y[t - 1]
    return y


@dataclass
class TrainingHistory:
    i_nce: np.ndarray           # 各ステップの I_NCE
    temperature: np.ndarray     # 各ステップの Gumbel 温度
    filter_weights: np.ndarray  # 各ステップのフィルタ λ（形は (steps, n_v)）
    i_nce_ema: np.ndarray | None = None  # I_NCE の指数移動平均
    bias: np.ndarray | None = None       # 各ステップのバイアス b（use_bias=True のときのみ）
    epoch_i_nce: np.ndarray | None = None  # エポックごとの I_NCE の EMA（収束判定を使ったときのみ）
    converged: bool | None = None          # 収束判定で打ち切ったか（収束判定を使ったときのみ）
    val_steps: np.ndarray | None = None    # 検証データで評価したステップ（validation を使ったときのみ）
    val_i_nce: np.ndarray | None = None    # 検証データ上の I_NCE（離散 h）
    best_step: int | None = None           # 検証 I_NCE が最大だったステップ（このときの重みを返す）


def train_rsmi(
    V: torch.Tensor,
    E: torch.Tensor,
    n_steps: int,
    batch_size: int,
    learn_filter: bool = True,
    init_weights=None,
    lr_critic: float = 1e-3,
    lr_filter: float = 1e-2,
    temperature_start: float = 1.0,
    temperature_end: float = 0.1,
    seed: int = 0,
    log_every: int = 500,
    temperature_schedule: str = "anneal",
    temperature_decay_rate: float = 5e-3,
    use_bias: bool = False,
    init_bias: float = 0.0,
    learn_bias: bool | None = None,
    init_scale: float = 0.5,
    critic_kwargs: dict | None = None,
    ema_alpha: float = 0.01,
    device: str | torch.device | None = None,
    n_h: int = 1,
    lr_bias: float | None = None,
    steps_per_epoch: int | None = None,
    convergence_tol: float | None = None,
    convergence_alpha: float = 0.5,
    min_steps: int = 0,
    validation: tuple[torch.Tensor, torch.Tensor] | None = None,
    validate_every: int = 0,
    n_levels: int | None = None,
    level_offset: float = 0.0,
    level_scale: float = 1.0,
    ordinal_form: str = "quadratic",
) -> tuple[CoarseGrainer, SeparableCritic, TrainingHistory]:
    """
    I_NCE をフィルタ Λ と critic θ の両方について Adam で最大化する。

      critic θ の更新   → 下界が真の I に近づく（I の推定が良くなる）
      フィルタ Λ の更新 → I そのものが大きくなる（粗視化が良くなる）

    learn_filter=False のときはフィルタを固定し、critic だけを学習する
    （Step3用。与えたフィルタの I を測るために使う）。

    拡張オプション（既定値では 2 次元イジング版と同じ挙動・同じ乱数列になる）:
      temperature_schedule  "anneal"（start→end へ指数的に下げる）
                            | "paper"（Eq. B9: max(end, start·exp(-rate·t))、rate=temperature_decay_rate）
      use_bias, init_bias   粗視化 λ·v + b のバイアス b を持つか（初期値 init_bias）
      learn_bias            b を学習するか（None なら learn_filter と同じ。対照フィルタで
                            λ を固定したまま閾値 b だけ学習するとき learn_filter=False, learn_bias=True）
      init_scale            λ のランダム初期化のスケール
      critic_kwargs         SeparableCritic の構造（embed_dim, hidden_h, hidden_e）
      ema_alpha             history.i_nce_ema の平滑化係数
      device                学習に使うデバイス（None なら V と同じ）
      n_h                   粗視化変数 h の成分数（既定 1）
      lr_bias               b の学習率（None なら lr_filter）
      steps_per_epoch, convergence_tol, convergence_alpha, min_steps
                            エポック（steps_per_epoch ステップ）ごとの平均 I_NCE を
                            EMA（係数 convergence_alpha）で平滑化し、min_steps 以降に
                            |ΔI_epoch| ≤ convergence_tol となったら打ち切る（論文 Eq. B10, B11）。
                            convergence_tol=None（既定）なら n_steps まで回す
      validation, validate_every
                            (V_val, E_val) を渡すと validate_every ステップごとに検証データで
                            I_NCE（離散 h）を測り、最大だった時点の重み（Λ, b, critic）を復元して返す
                            （critic の過学習＝訓練データの暗記に対する早期打ち切り）
      n_levels, level_offset, level_scale, ordinal_form
                            n_levels を与えると h を非負整数 {0..n_levels−1} にする（順序付きカテゴリカル、
                            CoarseGrainer 参照）。b の代わりにオフセット β_k のパラメータ（init_bias で初期値、
                            ordinal_bias_init 参照）を学習する
    V・E は前処理（スケーリング・標準化など）済みのテンソルを渡すこと。
    """
    if temperature_schedule not in ("anneal", "paper"):
        raise ValueError(f"unknown temperature_schedule: {temperature_schedule}")
    if learn_bias is None:
        learn_bias = learn_filter
    device = torch.device(device) if device is not None else V.device
    V, E = V.to(device), E.to(device)

    torch.manual_seed(seed)
    batch_generator = torch.Generator().manual_seed(seed)

    coarse_grainer = CoarseGrainer(V.shape[1], init_weights, init_scale=init_scale,
                                   use_bias=use_bias, init_bias=init_bias, n_h=n_h,
                                   n_levels=n_levels, level_offset=level_offset,
                                   level_scale=level_scale, ordinal_form=ordinal_form)
    coarse_grainer.filter_weights.requires_grad_(learn_filter)
    trainable_filter_params = []
    if learn_filter:
        trainable_filter_params.append(coarse_grainer.filter_weights)
    bias_params = []
    if coarse_grainer.bias is not None:
        coarse_grainer.bias.requires_grad_(learn_bias)
        if learn_bias:
            if lr_bias is None:
                trainable_filter_params.append(coarse_grainer.bias)
            else:
                bias_params.append(coarse_grainer.bias)
    use_relaxed_sampling = bool(trainable_filter_params or bias_params)

    critic = SeparableCritic(n_h=n_h, n_e=E.shape[1], **(critic_kwargs or {}))
    coarse_grainer.to(device)
    critic.to(device)

    param_groups = [{"params": critic.parameters(), "lr": lr_critic}]
    if trainable_filter_params:
        param_groups.append({"params": trainable_filter_params, "lr": lr_filter})
    if bias_params:
        param_groups.append({"params": bias_params, "lr": lr_bias})
    optimizer = torch.optim.Adam(param_groups)
    use_convergence = convergence_tol is not None and steps_per_epoch
    use_validation = validation is not None and validate_every > 0
    val_steps, val_values = [], []
    best_value, best_step, best_state = -math.inf, None, None
    epoch_history: list[float] = []
    converged = False

    batches = iterate_minibatches(len(V), batch_size, batch_generator)
    i_nce_history, temperature_history, weights_history, bias_history = [], [], [], []
    start_time = time.time()

    for step in range(n_steps):
        idx = next(batches)
        v, e = V[idx], E[idx]

        if use_relaxed_sampling:
            # 温度を徐々に下げて、離散的な粗視化に近づけていく
            if temperature_schedule == "paper":
                temperature = gumbel_temperature_paper(
                    step, temperature_start, temperature_end, temperature_decay_rate)
            else:
                temperature = gumbel_temperature(step, n_steps, temperature_start, temperature_end)
            h = coarse_grainer.sample_relaxed(v, temperature)
        else:
            temperature = float("nan")
            h = coarse_grainer.sample_hard(v)

        scores = critic(h, e)
        loss, i_nce = infonce_loss(scores)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        current_weights = coarse_grainer.filter_weights.detach().cpu().clone().numpy()
        i_nce_history.append(i_nce.item())
        temperature_history.append(temperature)
        weights_history.append(current_weights)
        if coarse_grainer.bias is not None:
            bias_value = coarse_grainer.bias.detach().cpu().numpy().copy()
            bias_history.append(float(bias_value) if bias_value.ndim == 0 else bias_value)

        if log_every and (step + 1) % log_every == 0:
            recent_mean = np.mean(i_nce_history[-log_every:])
            weights_str = np.array2string(current_weights, precision=2, suppress_small=True)
            bias_str = f"  b={np.round(bias_history[-1], 3)}" \
                if bias_history and np.size(bias_history[-1]) <= 8 else ""
            elapsed = time.time() - start_time
            print(f"    step {step + 1:5d}  I_NCE≈{recent_mean:.4f} nats  "
                  f"tau={temperature:.3f}  lambda={weights_str}{bias_str}  ({elapsed:.0f}s)")

        if use_validation and ((step + 1) % validate_every == 0 or step + 1 == n_steps):
            value, _ = evaluate_infonce(coarse_grainer, critic, validation[0], validation[1],
                                        min(batch_size, len(validation[0])), n_repeat=2,
                                        seed=seed + 7)
            val_steps.append(step + 1)
            val_values.append(value)
            if value > best_value:
                best_value, best_step = value, step + 1
                best_state = ({k: v.clone() for k, v in coarse_grainer.state_dict().items()},
                              {k: v.clone() for k, v in critic.state_dict().items()})

        if use_convergence and (step + 1) % steps_per_epoch == 0:
            epoch_mean = float(np.mean(i_nce_history[-steps_per_epoch:]))
            previous = epoch_history[-1] if epoch_history else None
            smoothed = epoch_mean if previous is None else \
                convergence_alpha * epoch_mean + (1.0 - convergence_alpha) * previous
            epoch_history.append(smoothed)
            if previous is not None and step + 1 >= min_steps and \
                    abs(smoothed - previous) <= convergence_tol:
                converged = True
                break

    if best_state is not None:
        coarse_grainer.load_state_dict(best_state[0])
        critic.load_state_dict(best_state[1])

    i_nce_array = np.array(i_nce_history)
    history = TrainingHistory(
        i_nce=i_nce_array,
        temperature=np.array(temperature_history),
        filter_weights=np.array(weights_history),
        i_nce_ema=exponential_moving_average(i_nce_array, ema_alpha),
        bias=np.array(bias_history) if bias_history else None,
        epoch_i_nce=np.array(epoch_history) if use_convergence else None,
        converged=converged if use_convergence else None,
        val_steps=np.array(val_steps) if use_validation else None,
        val_i_nce=np.array(val_values) if use_validation else None,
        best_step=best_step,
    )
    return coarse_grainer, critic, history


@torch.no_grad()
def evaluate_infonce(
    coarse_grainer: CoarseGrainer,
    critic: SeparableCritic,
    V: torch.Tensor,
    E: torch.Tensor,
    batch_size: int,
    n_repeat: int = 5,
    seed: int = 123,
) -> tuple[float, float]:
    """テストデータ上で（離散的な h を使って）I_NCE を評価する。戻り値は (平均, 標準誤差)。"""
    device = coarse_grainer.filter_weights.device
    V, E = V.to(device), E.to(device)
    generator = torch.Generator().manual_seed(seed)
    n_batches = len(V) // batch_size
    values = []
    for _ in range(n_repeat):
        order = torch.randperm(len(V), generator=generator)
        for k in range(n_batches):
            idx = order[k * batch_size:(k + 1) * batch_size]
            h = coarse_grainer.sample_hard(V[idx])
            _, i_nce = infonce_loss(critic(h, E[idx]))
            values.append(i_nce.item())
    mean = float(np.mean(values))
    std_error = float(np.std(values) / math.sqrt(len(values)))
    return mean, std_error
