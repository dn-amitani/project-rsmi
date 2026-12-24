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
    """温度を start から end まで指数的に下げるスケジュール。"""
    progress = step / max(1, n_steps - 1)  # 0 → 1
    return start * (end / start) ** progress


@dataclass
class TrainingHistory:
    i_nce: np.ndarray           # 各ステップの I_NCE
    temperature: np.ndarray     # 各ステップの Gumbel 温度
    filter_weights: np.ndarray  # 各ステップのフィルタ λ（形は (steps, n_v)）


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
) -> tuple[CoarseGrainer, SeparableCritic, TrainingHistory]:
    """
    I_NCE をフィルタ Λ と critic θ の両方について Adam で最大化する。

      critic θ の更新   → 下界が真の I に近づく（I の推定が良くなる）
      フィルタ Λ の更新 → I そのものが大きくなる（粗視化が良くなる）

    learn_filter=False のときはフィルタを固定し、critic だけを学習する
    （Step3用。与えたフィルタの I を測るために使う）。
    """
    torch.manual_seed(seed)
    batch_generator = torch.Generator().manual_seed(seed)

    coarse_grainer = CoarseGrainer(V.shape[1], init_weights)
    coarse_grainer.filter_weights.requires_grad_(learn_filter)
    critic = SeparableCritic(n_h=1, n_e=E.shape[1])

    param_groups = [{"params": critic.parameters(), "lr": lr_critic}]
    if learn_filter:
        param_groups.append({"params": [coarse_grainer.filter_weights], "lr": lr_filter})
    optimizer = torch.optim.Adam(param_groups)

    batches = iterate_minibatches(len(V), batch_size, batch_generator)
    i_nce_history, temperature_history, weights_history = [], [], []
    start_time = time.time()

    for step in range(n_steps):
        idx = next(batches)
        v, e = V[idx], E[idx]

        if learn_filter:
            # 温度を徐々に下げて、離散的な粗視化に近づけていく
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

        current_weights = coarse_grainer.filter_weights.detach().clone().numpy()
        i_nce_history.append(i_nce.item())
        temperature_history.append(temperature)
        weights_history.append(current_weights)

        if log_every and (step + 1) % log_every == 0:
            recent_mean = np.mean(i_nce_history[-log_every:])
            weights_str = np.array2string(current_weights, precision=2, suppress_small=True)
            elapsed = time.time() - start_time
            print(f"    step {step + 1:5d}  I_NCE≈{recent_mean:.4f} nats  "
                  f"tau={temperature:.3f}  lambda={weights_str}  ({elapsed:.0f}s)")

    history = TrainingHistory(
        i_nce=np.array(i_nce_history),
        temperature=np.array(temperature_history),
        filter_weights=np.array(weights_history),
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
