"""粗視化写像 Λ（CoarseGrainer）と InfoNCE 用の critic。"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


# =============================================================================
# 難しさ③：h が離散 → Gumbel-sigmoid による連続緩和（粗視化写像 Λ）
# =============================================================================
class CoarseGrainer(nn.Module):
    """
    V 上の線形フィルタ λ を使って、ブロック v から 1 個の粗視化スピン h = ±1 を作る。

        P(h = +1 | v) = sigmoid(λ · v + b)

    学習時は Gumbel-sigmoid（Binary Concrete）で連続緩和し、微分できるようにする。

    use_bias=False（既定、2 次元イジング版）ではバイアス b は持たない（b = 0）。
    質量のような非負の入力を二値化するときは use_bias=True にして閾値 -b も学習する。
    入力 v の前処理（スケーリング等）はこのクラスの外で済ませておく。
    """

    def __init__(self, n_v: int, init_weights=None, init_scale: float = 0.5,
                 use_bias: bool = False, init_bias: float = 0.0, n_h: int = 1):
        super().__init__()
        # n_h=1（既定）: λ の形は (n_v,)、h の形は (batch, 1)
        # n_h>1         : λ の形は (n_v, n_h)、b の形は (n_h,)、h の形は (batch, n_h)
        self.n_h = n_h
        shape = (n_v,) if n_h == 1 else (n_v, n_h)
        if init_weights is None:
            init = init_scale * torch.randn(*shape)
        else:
            init = torch.as_tensor(init_weights, dtype=torch.float32).clone().reshape(shape)
        self.filter_weights = nn.Parameter(init)  # λ
        # バイアスは乱数を使わずに初期化する（use_bias=False の結果を変えないため）
        if not use_bias:
            self.bias = None
        elif n_h == 1:
            self.bias = nn.Parameter(torch.tensor(float(init_bias)))
        else:
            self.bias = nn.Parameter(torch.as_tensor(init_bias, dtype=torch.float32)
                                     * torch.ones(n_h))

    def logits(self, v: torch.Tensor) -> torch.Tensor:
        logits = v @ self.filter_weights  # (batch,) または (batch, n_h)
        if self.bias is not None:
            logits = logits + self.bias
        return logits

    def _as_h(self, h: torch.Tensor) -> torch.Tensor:
        return h.unsqueeze(1) if self.n_h == 1 else h

    def sample_relaxed(self, v: torch.Tensor, temperature: float) -> torch.Tensor:
        """学習用：連続緩和した h ∈ (-1, 1) を返す。temperature → 0 で ±1 に近づく。"""
        noise_shape = (v.shape[0],) if self.n_h == 1 else (v.shape[0], self.n_h)
        u = torch.rand(*noise_shape, device=v.device).clamp(1e-6, 1 - 1e-6)
        logistic_noise = torch.log(u) - torch.log1p(-u)  # Gumbel 2 個の差と同じ分布
        prob_up = torch.sigmoid((self.logits(v) + logistic_noise) / temperature)
        h = 2.0 * prob_up - 1.0  # (0, 1) → (-1, 1)
        return self._as_h(h)     # (batch, n_h)

    @torch.no_grad()
    def sample_hard(self, v: torch.Tensor) -> torch.Tensor:
        """評価用：P(h|v) から離散的な h = ±1 をサンプルする。"""
        prob_up = torch.sigmoid(self.logits(v))
        is_up = (torch.rand_like(prob_up) < prob_up).float()
        h = 2.0 * is_up - 1.0
        return self._as_h(h)  # (batch, n_h)


# =============================================================================
# 難しさ②：I が直接測れない → InfoNCE（N 択クイズ）
# =============================================================================
def make_mlp(n_in: int, n_hidden: int, n_out: int, depth: int = 2) -> nn.Sequential:
    """全結合 + ReLU を depth 回重ね、最後に線形層を付けた MLP。"""
    layers = []
    width = n_in
    for _ in range(depth):
        layers.append(nn.Linear(width, n_hidden))
        layers.append(nn.ReLU())
        width = n_hidden
    layers.append(nn.Linear(width, n_out))
    return nn.Sequential(*layers)


class SeparableCritic(nn.Module):
    """
    分離型 critic：f(h, e) = u(h) · w(e)

    h と e を別々のネットワークでベクトルに埋め込み、内積を点数にする。
    バッチ全体の点数行列 S[i, j] = f(h_i, e_j) は行列積 1 回で計算できる。
    """

    def __init__(self, n_h: int, n_e: int, embed_dim: int = 16,
                 hidden_h: int = 32, hidden_e: int = 128):
        super().__init__()
        self.embed_h = make_mlp(n_h, hidden_h, embed_dim)
        self.embed_e = make_mlp(n_e, hidden_e, embed_dim)

    def forward(self, h: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        return self.embed_h(h) @ self.embed_e(e).T  # (batch, batch)


def align_sign(
    weights: np.ndarray,
    bias: float | np.ndarray | None = None,
) -> np.ndarray | tuple[np.ndarray, float | np.ndarray]:
    """
    h → -h（logit = λ·v + b → -(λ·v + b)）の対称性があるので、
    λ の成分の和が正になるように符号をそろえる（表示・保存用）。
    bias を渡したときは同じ符号を掛けた (weights, bias) の組を返す。
    weights が (n_v, n_h) のときは出力成分（列）ごとに符号をそろえる。
    """
    if weights.ndim == 2:
        total = weights.sum(axis=0)
        sign = np.where(total < 0, -1.0, 1.0)
    else:
        total = weights.sum()
        sign = float(np.sign(total)) if total != 0 else 1.0
    aligned_weights = weights * sign
    if bias is None:
        return aligned_weights
    return aligned_weights, bias * sign
