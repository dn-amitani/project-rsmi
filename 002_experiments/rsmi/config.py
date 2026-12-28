"""物理定数と実行設定。"""

from __future__ import annotations

import math
from dataclasses import dataclass


# 2 次元イジング模型（J=1, k_B=1）の厳密な臨界点
BETA_C = 0.5 * math.log(1.0 + math.sqrt(2.0))  # ≈ 0.4407
T_C = 1.0 / BETA_C                              # ≈ 2.269

LOG2 = math.log(2.0)  # 1 ビット = log 2 nats（粗視化スピン 1 個が持てる情報量の上限）


# =============================================================================
# 実行設定
# =============================================================================
@dataclass
class Settings:
    # --- 学習用データ ---
    lattice_size: int        # 格子の一辺 L
    n_configs: int           # 保存する配位の枚数
    n_burn_in: int           # 熱平衡化のために捨てるスイープ数
    n_thin: int              # 配位を 1 枚保存するごとに挟むスイープ数
    n_windows: int           # 1 枚の配位から切り出す窓の数
    # --- 学習 ---
    train_steps: int         # フィルタ学習のステップ数
    eval_steps: int          # フィルタ比較で critic だけを学習するステップ数
    batch_size: int          # InfoNCE の N（N 択クイズの選択肢の数）
    # --- くりこみ解析 ---
    rg_lattice_size: int     # 解析用の格子の一辺
    rg_n_configs: int        # 解析用の配位の枚数
    rg_n_steps: int          # くりこみ変換を繰り返す回数


QUICK_SETTINGS = Settings(
    lattice_size=32, n_configs=600, n_burn_in=100, n_thin=2, n_windows=8,
    train_steps=1500, eval_steps=600, batch_size=128,
    rg_lattice_size=64, rg_n_configs=60, rg_n_steps=3,
)

DEFAULT_SETTINGS = Settings(
    lattice_size=64, n_configs=3000, n_burn_in=300, n_thin=2, n_windows=8,
    train_steps=5000, eval_steps=2000, batch_size=256,
    rg_lattice_size=128, rg_n_configs=200, rg_n_steps=4,
)


# =============================================================================
# 003：1 次元チッピング・凝集模型（設計書 003_code_design.md §3.4, §4, §5.2）
# =============================================================================
W_C = 1.0 / 3.0  # ρ = 1 での転移点 w_c = 1 / ((1+ρ)^2 − 1)


@dataclass
class ChippingSettings:
    # --- STEP 1：サンプリング ---
    L: int                         # 格子サイズ
    n_chains: int                  # 独立チェーン数 R
    n_burn_in_low: int             # w < w_burn_threshold の burn-in スイープ数
    n_burn_in_high: int            # w ≥ w_burn_threshold の burn-in スイープ数
    n_samples: int                 # 1 つの w で保存する配位数
    n_thin: int                    # 保存間隔（スイープ）
    w_grid: tuple[float, ...]      # w スキャンの点
    rho: float = 1.0
    w_burn_threshold: float = 0.3
    n_condensate_chains: int = 16  # 合流チェック用の init="condensate" チェーン数（w > 0.3）
    # --- STEP 2：(V, B, E) ---
    block_size: int = 8            # L_V
    buffer_width: int = 8          # L_B
    env_width: int | None = None   # None = 系の残り全部
    n_windows: int = 4             # 1 配位あたりの窓数（≤ 4）
    test_fraction: float = 0.2     # テストに回すチェーンの割合（チェーン＝配位単位で分割）
    val_fraction: float = 0.1      # 検証（critic の早期打ち切り）に回すチェーンの割合
    v_transform: str = "linear"
    e_transform: str = "linear"   # log1p は A4 で比較（§4.3）
    # --- STEP 3：学習 ---
    batch_size: int = 400          # K
    lr: float = 5e-3               # Λ・θ 共通
    max_epochs: int = 50
    convergence_tol: float = 1e-3  # |ΔI_epoch| ≤ tol（EMA α=0.5）で収束
    eval_steps: int = 2000         # 固定フィルタで critic を新規学習する最大ステップ数
    validate_every: int = 25       # 検証データで critic を評価する間隔（最良時点を採用）
    n_seeds: int = 5
    temperature_start: float = 0.75
    temperature_end: float = 0.1
    temperature_decay_rate: float = 5e-3
    ema_alpha: float = 0.01
    n_h: int = 1
    h_type: str = "binary"         # "binary"（h = ±1）| "integer"（h ∈ {0..h_max}、順序付きカテゴリカル）
    h_max: int | None = None       # integer の上限 M（None = 総質量 ρL）
    ordinal_form: str = "quadratic"  # integer のオフセット β_k："quadratic"（b·k − κk²/2）| "free"
    paper_arch: bool = False
    # --- 対照フィルタ・アブレーション ---
    control_w_grid: tuple[float, ...] = (0.1, 0.33, 1.0)
    control_bias_lr: float = 0.05
    ablation_w_grid: tuple[float, ...] = (0.05, 0.33, 1.0)
    ablation_n_seeds: int = 2
    fig12a_w: tuple[float, ...] = (0.02, 0.33, 5.0)

    def n_burn_in(self, w: float) -> int:
        return self.n_burn_in_high if w >= self.w_burn_threshold else self.n_burn_in_low


CHIPPING_QUICK = ChippingSettings(
    L=64, n_chains=64, n_burn_in_low=1_000, n_burn_in_high=3_000, n_samples=1_000, n_thin=20,
    w_grid=(0.05, 0.2, 0.33, 0.5, 1.0),
    batch_size=200, max_epochs=40, eval_steps=500, n_seeds=2, ablation_n_seeds=1,
)

CHIPPING_DEFAULT = ChippingSettings(
    L=256, n_chains=128, n_burn_in_low=5_000, n_burn_in_high=40_000, n_samples=8_000, n_thin=50,
    w_grid=(0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.33, 0.36, 0.4, 0.5, 0.8, 1.0),
)

CHIPPING_PAPER = ChippingSettings(
    L=256, n_chains=256, n_burn_in_low=10_000, n_burn_in_high=80_000, n_samples=20_000, n_thin=50,
    w_grid=(0.0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.33, 0.36, 0.4, 0.45, 0.5, 0.6, 0.8, 1.0),
    eval_steps=3000,
)

CHIPPING_PRESETS = {"quick": CHIPPING_QUICK, "default": CHIPPING_DEFAULT, "paper": CHIPPING_PAPER}
