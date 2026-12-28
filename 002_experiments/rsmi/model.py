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

    n_levels を与えると、h を非負整数 k ∈ {0, 1, ..., n_levels−1} にする（順序付きカテゴリカル）:

        P(h = k | v) ∝ exp(k · (λ · v) + β_k)

    h の分布は v に s = λ·v だけを通して依存し（1 本のフィルタ）、s が大きいほど h は大きくなる。
    オフセット β_k は self.bias から作る（use_bias は無視）:
      ordinal_form="quadratic"（既定）: β_k = b·k − κ k²/2、self.bias = [b, log κ]。
          P(h=k|v) ∝ exp(−κ (k − μ)²/2)、μ = (λ·v + b)/κ の離散ガウス（幅 1/√κ、単峰で単調）
      ordinal_form="free": β_k を n_levels 個の自由なパラメータとして学習する
    学習時は Gumbel-softmax で one-hot y を緩和し h = Σ_k k y_k とする。
    critic には (h − level_offset) / level_scale を渡す。
    """

    def __init__(self, n_v: int, init_weights=None, init_scale: float = 0.5,
                 use_bias: bool = False, init_bias: float = 0.0, n_h: int = 1,
                 n_levels: int | None = None, level_offset: float = 0.0,
                 level_scale: float = 1.0, ordinal_form: str = "quadratic"):
        super().__init__()
        if n_levels is not None and (n_h != 1 or n_levels < 2):
            raise ValueError("ordinal h needs n_h == 1 and n_levels >= 2")
        if ordinal_form not in ("quadratic", "free"):
            raise ValueError(f"unknown ordinal_form: {ordinal_form}")
        # n_h=1（既定）: λ の形は (n_v,)、h の形は (batch, 1)
        # n_h>1         : λ の形は (n_v, n_h)、b の形は (n_h,)、h の形は (batch, n_h)
        self.n_h = n_h
        self.n_levels = n_levels
        self.ordinal_form = ordinal_form
        self.level_offset = float(level_offset)
        self.level_scale = float(level_scale)
        shape = (n_v,) if n_h == 1 else (n_v, n_h)
        if init_weights is None:
            init = init_scale * torch.randn(*shape)
        else:
            init = torch.as_tensor(init_weights, dtype=torch.float32).clone().reshape(shape)
        self.filter_weights = nn.Parameter(init)  # λ
        if n_levels is not None:
            if np.ndim(init_bias) == 0:
                if init_bias != 0:
                    raise ValueError("ordinal h: init_bias must be an array (see ordinal_bias_init)")
                init_bias = ordinal_bias_init(n_levels, level_offset, 1.0, ordinal_form)
            self.bias = nn.Parameter(torch.as_tensor(init_bias, dtype=torch.float32).clone()
                                     .reshape(-1))
            self.register_buffer("levels", torch.arange(n_levels, dtype=torch.float32))
            return
        # バイアスは乱数を使わずに初期化する（use_bias=False の結果を変えないため）
        if not use_bias:
            self.bias = None
        elif n_h == 1:
            self.bias = nn.Parameter(torch.tensor(float(init_bias)))
        else:
            self.bias = nn.Parameter(torch.as_tensor(init_bias, dtype=torch.float32)
                                     * torch.ones(n_h))

    @property
    def is_ordinal(self) -> bool:
        return self.n_levels is not None

    def ordinal_offsets(self) -> torch.Tensor:
        """順序付き h のオフセット β_k（形 (n_levels,)）。"""
        if self.ordinal_form == "free":
            return self.bias
        b, log_kappa = self.bias[0], self.bias[1]
        return b * self.levels - 0.5 * torch.exp(log_kappa) * self.levels ** 2

    def logits(self, v: torch.Tensor) -> torch.Tensor:
        logits = v @ self.filter_weights  # (batch,) または (batch, n_h)
        if self.is_ordinal:
            return logits.unsqueeze(1) * self.levels + self.ordinal_offsets()  # (batch, n_levels)
        if self.bias is not None:
            logits = logits + self.bias
        return logits

    def _as_h(self, h: torch.Tensor) -> torch.Tensor:
        return h.unsqueeze(1) if self.n_h == 1 else h

    def _scale_level(self, k: torch.Tensor) -> torch.Tensor:
        return ((k - self.level_offset) / self.level_scale).unsqueeze(1)  # (batch, 1)

    def _gumbel_noise(self, v: torch.Tensor) -> torch.Tensor:
        u = torch.rand(v.shape[0], self.n_levels, device=v.device).clamp(1e-6, 1 - 1e-6)
        return -torch.log(-torch.log(u))

    @torch.no_grad()
    def expected_level(self, v: torch.Tensor) -> torch.Tensor:
        """順序付き h の条件付き期待値 E[h | v]（整数の単位、形は (batch,)）。"""
        return torch.softmax(self.logits(v), dim=1) @ self.levels

    def sample_relaxed(self, v: torch.Tensor, temperature: float) -> torch.Tensor:
        """学習用：連続緩和した h ∈ (-1, 1) を返す。temperature → 0 で ±1 に近づく。
        順序付きなら Gumbel-softmax の y から h = Σ_k k y_k（スケール済み）を返す。"""
        if self.is_ordinal:
            y = torch.softmax((self.logits(v) + self._gumbel_noise(v)) / temperature, dim=1)
            return self._scale_level(y @ self.levels)
        noise_shape = (v.shape[0],) if self.n_h == 1 else (v.shape[0], self.n_h)
        u = torch.rand(*noise_shape, device=v.device).clamp(1e-6, 1 - 1e-6)
        logistic_noise = torch.log(u) - torch.log1p(-u)  # Gumbel 2 個の差と同じ分布
        prob_up = torch.sigmoid((self.logits(v) + logistic_noise) / temperature)
        h = 2.0 * prob_up - 1.0  # (0, 1) → (-1, 1)
        return self._as_h(h)     # (batch, n_h)

    @torch.no_grad()
    def sample_hard(self, v: torch.Tensor) -> torch.Tensor:
        """評価用：P(h|v) から離散的な h = ±1（順序付きなら整数 k）をサンプルする。"""
        if self.is_ordinal:
            k = torch.argmax(self.logits(v) + self._gumbel_noise(v), dim=1)  # Gumbel-max
            return self._scale_level(k.float())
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


def ordinal_bias_init(n_levels: int, center: float, curvature: float,
                      ordinal_form: str = "quadratic") -> np.ndarray:
    """
    順序付き h の self.bias の初期値。β_k = −curvature · (k − center)² / 2（+ 定数）に相当し、
    λ·v = curvature · x のとき h は平均 center + x、幅 ≈ 1/√curvature の離散ガウス分布になる。
    quadratic → [b, log κ] = [curvature·center, log curvature]、free → β_k（形 (n_levels,)）。
    """
    if ordinal_form == "quadratic":
        return np.array([curvature * center, np.log(curvature)])
    k = np.arange(n_levels, dtype=float)
    return -0.5 * curvature * (k - center) ** 2


def align_ordinal(weights: np.ndarray, bias: np.ndarray, n_levels: int,
                  ordinal_form: str = "quadratic") -> tuple[np.ndarray, np.ndarray]:
    """
    順序付き h の h → M − h（M = n_levels − 1）の対称性を除き、λ の成分の和を正にそろえる。
    λ → −λ と β_k → β_{M−k} で P(h = k) が P(h = M − k) に移るだけで、情報量は変わらない。
    quadratic では β_{M−k} = (κM − b)·k − κk²/2 + 定数 なので b → κM − b（κ はそのまま）。
    """
    if weights.sum() >= 0:
        return weights, bias
    bias = np.asarray(bias, dtype=float)
    if ordinal_form == "free":
        return -weights, bias[::-1].copy()
    b, log_kappa = bias
    return -weights, np.array([np.exp(log_kappa) * (n_levels - 1) - b, log_kappa])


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
