"""窓の幾何（V・B・E）と、配位から (v, e) の組を切り出す処理。"""

from __future__ import annotations

import numpy as np


class WindowGeometry:
    """
    W×W の窓の中に V・B・E を同心円状に配置する。
    W = block_size + 2 * buffer_width + 2 * env_width
    この W（やV/B/E ）のサイズで、モンテカルロ配位からcriticに範囲を切り出すことになる。

        ┌──────────── E（幅 env_width の殻）────────────┐
        │   ┌──── B（幅 buffer_width の殻）────┐          │
        │   │      ┌── V ──────────┐           │          │
        │   │      │ block × block │           │          │
        │   │      └───────────────┘           │          │
        │   └──────────────────────────────────┘          │
        └─────────────────────────────────────────────────┘
    """

    def __init__(self, block_size: int = 2, buffer_width: int = 2, env_width: int = 4):
        self.block_size = block_size
        self.buffer_width = buffer_width
        self.env_width = env_width
        self.window_size = block_size + 2 * buffer_width + 2 * env_width

        # V は窓の中央にある block_size × block_size の正方形
        v_start = env_width + buffer_width
        v_end = v_start + block_size
        self.v_rows = slice(v_start, v_end)
        self.v_cols = slice(v_start, v_end)

        # E は「V ∪ B」の外側すべて
        inner_start = env_width
        inner_end = env_width + block_size + 2 * buffer_width
        is_inner = np.zeros((self.window_size, self.window_size), dtype=bool)
        is_inner[inner_start:inner_end, inner_start:inner_end] = True
        self.env_mask = ~is_inner

        self.n_v = block_size * block_size
        self.n_e = int(self.env_mask.sum())


def extract_v_e_pairs(
    configs: np.ndarray,
    geom: WindowGeometry,
    n_windows: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    r"""
    各配位からランダムな位置に窓を取り、(v, e) の組を切り出す。

    - B の部分は使わずに捨てる（＝ B についての周辺化）
    - 確率を求めるならBについて和を取る必要があるが、今回はサンプリングなので単に捨てるだけでよい。
    - なぜなら、Bは確率通りの頻度で様々な配位をとっているため、和（\sum_b）を取るのと同じ効果がサンプリングで得られる。
    - 並進対称性があるので、1 枚の配位から n_windows 個の窓を取ってよい
    - 周期境界条件を仮定しているので、窓が格子の端をまたいでも正しく切り出せるようにしている。

    戻り値: V の形 (サンプル数, n_v)、E の形 (サンプル数, n_e)
    """
    _, L, _ = configs.shape
    offsets = np.arange(geom.window_size)

    v_list, e_list = [], []
    for config in configs:
        # 窓の左上の座標をランダムに選ぶ
        top = rng.integers(0, L, size=n_windows)
        left = rng.integers(0, L, size=n_windows)

        # 窓内の各マスの (行, 列) 座標。% L で周期境界をまたいでも切り出せる。
        # rows, cols の形は (n_windows, W, W) にブロードキャストされる。
        rows = (top[:, None, None] + offsets[None, :, None]) % L
        cols = (left[:, None, None] + offsets[None, None, :]) % L
        windows = config[rows, cols]  # (n_windows, W, W)

        v = windows[:, geom.v_rows, geom.v_cols].reshape(n_windows, -1)
        e = windows[:, geom.env_mask]
        v_list.append(v)
        e_list.append(e)

    V = np.concatenate(v_list).astype(np.float32)
    E = np.concatenate(e_list).astype(np.float32)

    # 同じ配位から取った窓が同じミニバッチに偏らないようシャッフル
    order = rng.permutation(len(V))
    return V[order], E[order]


# =============================================================================
# 入力前処理（モデルの外で行い、モデルには前処理済みの配列だけを渡す）
# =============================================================================
def transform_inputs(
    x: np.ndarray,
    kind: str = "linear",
    scale: float = 1.0,
    shift: float = 0.0,
) -> np.ndarray:
    """
    非負の整数（質量など）を含む入力を変換する。±1 スピンでは既定値（恒等変換）のままでよい。

      linear   : (x - shift) / scale  （例：質量 m に shift=ρ, scale=ρ で平均引き (m - ρ)/ρ）
      log1p    : log(1 + x)           （重い裾をもつ入力の外れ値を抑える）
    """
    if kind == "linear":
        y = (x - shift) / scale
    elif kind == "log1p":
        y = np.log1p(x)
    else:
        raise ValueError(f"unknown transform: {kind}")
    return np.asarray(y, dtype=np.float32)


class FeatureStandardizer:
    """特徴ごとの標準化 (x - mean) / std。平均・標準偏差は学習データだけから求める。"""

    def __init__(self, eps: float = 1e-6):
        self.eps = eps
        self.mean: np.ndarray | None = None
        self.std: np.ndarray | None = None

    def fit(self, x: np.ndarray) -> "FeatureStandardizer":
        self.mean = x.mean(axis=0)
        self.std = x.std(axis=0) + self.eps
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        if self.mean is None:
            raise RuntimeError("call fit() before transform()")
        return ((x - self.mean) / self.std).astype(np.float32)
