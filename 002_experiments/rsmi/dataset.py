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
# 1 次元（リング）版：... E | B (L_B) | V (L_V) | B (L_B) | E ...
# =============================================================================
class Geometry1D:
    """
    周期境界の長さ L のリング上に V・B・E を置く（V の先頭サイトからの相対位置で表す）。

      V : 0 .. L_V-1
      B : L_V .. L_V+L_B-1  と  -L_B .. -1
      E : env_width=None なら残り全部（L_V+L_B .. L-L_B-1）、
          整数なら V の両側に幅 env_width ずつ（-L_B-env_width .. -L_B-1 と L_V+L_B .. L_V+L_B+env_width-1）
    """

    def __init__(self, L: int, block_size: int = 8, buffer_width: int = 8,
                 env_width: int | None = None):
        if env_width is None:
            n_e = L - block_size - 2 * buffer_width
        else:
            n_e = 2 * env_width
        if block_size < 1 or buffer_width < 0 or n_e < 1 or \
                block_size + 2 * buffer_width + n_e > L:
            raise ValueError(f"window does not fit into the ring: L={L}, L_V={block_size}, "
                             f"L_B={buffer_width}, env_width={env_width}")
        self.L = L
        self.block_size = block_size
        self.buffer_width = buffer_width
        self.env_width = env_width

        self.v_offsets = np.arange(block_size)
        self.b_offsets = np.concatenate([np.arange(block_size, block_size + buffer_width),
                                         np.arange(-buffer_width, 0)])
        e_start = block_size + buffer_width
        if env_width is None:
            self.e_offsets = np.arange(e_start, L - buffer_width)
        else:
            self.e_offsets = np.concatenate([
                np.arange(-buffer_width - env_width, -buffer_width),
                np.arange(e_start, e_start + env_width),
            ])
        self.n_v = block_size
        self.n_e = len(self.e_offsets)

    def __repr__(self) -> str:
        return (f"Geometry1D(L={self.L}, L_V={self.block_size}, L_B={self.buffer_width}, "
                f"env_width={self.env_width}, n_e={self.n_e})")


def extract_v_e_pairs_1d(
    configs: np.ndarray,
    geom: Geometry1D,
    n_windows: int,
    rng: np.random.Generator,
    reflect: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """
    (n_configs, L) の配位から、ランダムなオフセット s の窓を n_windows 個ずつ取り、
    (v, e) の組を切り出す（np.roll(config, -s) 相当のインデックス、周期境界）。
    reflect=True なら各窓を確率 1/2 で左右反転する（反転対称性によるデータ拡張）。
    戻り値は全体をシャッフルした V (N, n_v), E (N, n_e)（float32）。
    """
    n_configs, L = configs.shape
    if L != geom.L:
        raise ValueError(f"configs have L={L} but geometry has L={geom.L}")
    starts = rng.integers(0, L, size=(n_configs, n_windows))
    if reflect:
        signs = np.where(rng.random((n_configs, n_windows)) < 0.5, -1, 1)
    else:
        signs = np.ones((n_configs, n_windows), dtype=int)
    rows = np.arange(n_configs)[:, None, None]

    def take(offsets):
        idx = (starts[:, :, None] + signs[:, :, None] * offsets[None, None, :]) % L
        return configs[rows, idx].reshape(n_configs * n_windows, len(offsets))

    V = take(geom.v_offsets).astype(np.float32)
    E = take(geom.e_offsets).astype(np.float32)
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
