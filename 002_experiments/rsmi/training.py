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
                                   use_bias=use_bias, init_bias=init_bias)
    coarse_grainer.filter_weights.requires_grad_(learn_filter)
    trainable_filter_params = []
    if learn_filter:
        trainable_filter_params.append(coarse_grainer.filter_weights)
    if coarse_grainer.bias is not None:
        coarse_grainer.bias.requires_grad_(learn_bias)
        if learn_bias:
            trainable_filter_params.append(coarse_grainer.bias)
    use_relaxed_sampling = bool(trainable_filter_params)

    critic = SeparableCritic(n_h=1, n_e=E.shape[1], **(critic_kwargs or {}))
    coarse_grainer.to(device)
    critic.to(device)

    param_groups = [{"params": critic.parameters(), "lr": lr_critic}]
    if trainable_filter_params:
        param_groups.append({"params": trainable_filter_params, "lr": lr_filter})
    optimizer = torch.optim.Adam(param_groups)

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
            bias_history.append(coarse_grainer.bias.item())

        if log_every and (step + 1) % log_every == 0:
            recent_mean = np.mean(i_nce_history[-log_every:])
            weights_str = np.array2string(current_weights, precision=2, suppress_small=True)
            bias_str = f"  b={bias_history[-1]:.3f}" if bias_history else ""
            elapsed = time.time() - start_time
            print(f"    step {step + 1:5d}  I_NCE≈{recent_mean:.4f} nats  "
                  f"tau={temperature:.3f}  lambda={weights_str}{bias_str}  ({elapsed:.0f}s)")

    i_nce_array = np.array(i_nce_history)
    history = TrainingHistory(
        i_nce=i_nce_array,
        temperature=np.array(temperature_history),
        filter_weights=np.array(weights_history),
        i_nce_ema=exponential_moving_average(i_nce_array, ema_alpha),
        bias=np.array(bias_history) if bias_history else None,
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
