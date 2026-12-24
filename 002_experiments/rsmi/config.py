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
