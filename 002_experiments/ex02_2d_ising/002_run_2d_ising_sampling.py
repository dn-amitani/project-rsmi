#!/usr/bin/env python3
"""
RSMI-NE チュートリアル：2次元イジング模型で「最適な粗視化フィルタ」を学習する
（rsmi_ne_2d_ising_sampling.py を Python 中級者向けに読みやすく書き直し、
  rsmi/ パッケージに分割した版。このファイルは全体の流れだけを書いた入口）

解説記事の 4 つの「難しさ → 近似」に対応させて、処理を STEP ごとの関数に分けています。

  STEP 1  難しさ① 分布が計算できない       → クラスター更新モンテカルロでサンプリング
  STEP 2  難しさ② サンプルから I が測れない → InfoNCE 下界（N 択クイズ = N クラス分類）
          難しさ③ h が離散で微分できない    → Gumbel-sigmoid で連続緩和
  STEP 3  難しさ④ 下界ならではの限界        → 他のフィルタと I_NCE を比較
  STEP 4  解析：学習したフィルタを「くりこみ変換」として繰り返し適用する
          粗視化後の配位を最近接イジング模型 βH' = -K' Σ s_i s_j で近似し、
          実効結合 K の流れ（K → K' の RG 写像と固定点）をプロットする（fig6）

記号と変数名の対応
  V（注目ブロック）, B（バッファ）, E（環境）, λ → filter_weights, H（粗視化スピン）

実行例（ex02_2d_ising/ で実行）:
    python 002_run_2d_ising_sampling.py --outdir out       # 標準設定（CPU で数分）
    python 002_run_2d_ising_sampling.py --quick            # 動作確認用の軽量設定
    python 002_run_2d_ising_sampling.py --show             # 図を画面にも表示
図は --outdir（既定はこのファイルと同じディレクトリの rsmi_out/）に PNG で保存されます。
"""

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import torch

from rsmi.config import DEFAULT_SETTINGS, QUICK_SETTINGS, T_C
from rsmi.dataset import WindowGeometry
from rsmi.experiment import (
    make_reference_filters,
    step1_sample_and_make_dataset,
    step2_learn_filter,
    step3_compare_filters,
    step4_rg_analysis,
)
from rsmi.plots import (
    plot_coupling_flow,
    plot_critical_correlation,
    plot_filter_comparison,
    plot_rg_flow,
    plot_rg_snapshots,
    plot_training_and_filter,
)


HOW_TO_READ = """
How to read the results
-----------------------
* fig1: lambda converges to (nearly) equal positive weights -> RSMI rediscovers the
        majority-rule block spin from the info-theoretic principle alone.
* fig2: learned ~ majority rule > decimation > random/checkerboard: an "antiferro"
        filter throws away the long-range ferromagnetic information.
* fig3/4: T<Tc flows to the ordered fixed point (all aligned, NN corr -> 1),
          T>Tc flows to the disordered fixed point (NN corr -> 0),
          T=Tc stays (approximately) invariant: the critical fixed point.
* fig5: at Tc the coarse-grained correlation functions line up on one power law
        G ~ r^(-1/4): the system looks the same at every scale.
* fig6: each coarse-grained ensemble is fitted by an NN Ising model beta*H' = -K' sum s_i s_j
        (pseudo-likelihood). K flows to infinity (ordered fixed point) for T<Tc, to 0
        (disordered fixed point) for T>Tc, and stays near K_c (unstable critical fixed point)
        for T=Tc. In the K -> K' map, fixed points lie on the diagonal K' = K.
"""


# =============================================================================
# メイン
# =============================================================================
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RSMI-NE tutorial on the 2D Ising model")
    parser.add_argument("--quick", action="store_true", help="軽量設定で動作確認")
    parser.add_argument("--show", action="store_true", help="図を画面に表示する")
    parser.add_argument("--outdir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "rsmi_out"))
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    settings = QUICK_SETTINGS if args.quick else DEFAULT_SETTINGS

    os.makedirs(args.outdir, exist_ok=True)
    if not args.show:
        plt.switch_backend("Agg")
    torch.set_num_threads(max(1, os.cpu_count() or 1))

    rng = np.random.default_rng(args.seed)
    geom = WindowGeometry(block_size=2, buffer_width=2, env_width=4) # criticに渡す窓の幾何情報
    block_size = geom.block_size

    print("=" * 72)
    print(f"RSMI-NE tutorial: 2D Ising model at T = Tc = {T_C:.4f}")
    print(f"  window {geom.window_size}x{geom.window_size}: |V|={geom.n_v}, "
          f"buffer width={geom.buffer_width}, "
          f"|E|={geom.n_e} spins (shell width {geom.env_width})")
    print("=" * 72)

    # --- STEP 1 ---
    # 系全体をサンプリングした後、criticに渡す準備として系の中から一部（幅W）でペア(v, e) を切り出す。
    V_train, E_train, V_test, E_test = step1_sample_and_make_dataset(settings, geom, rng)
    # --- STEP 2 ---
    learned_weights, history = step2_learn_filter(V_train, E_train, settings, args.seed)
    filters = make_reference_filters(learned_weights, block_size, args.seed)
    results = step3_compare_filters(filters, V_train, E_train, V_test, E_test, settings, args.seed)

    print("\n[Figures] training / filter / comparison")
    plot_training_and_filter(history, learned_weights, block_size, settings.train_steps, args.outdir)
    plot_filter_comparison(results, args.outdir)

    # --- STEP 4：くりこみ解析 ---
    temperature_ratios = [0.90, 0.95, 1.00, 1.05, 1.10]  # T / Tc
    flows = step4_rg_analysis(learned_weights, block_size, temperature_ratios, settings, rng)

    n_levels = settings.rg_n_steps + 1  # 粗視化前（step 0）を含む
    plot_rg_snapshots(flows, temperature_ratios, n_levels, args.outdir)
    plot_rg_flow(flows, temperature_ratios, n_levels, args.outdir)
    plot_coupling_flow(flows, temperature_ratios, n_levels, args.outdir)
    plot_critical_correlation(flows[1.00], block_size, settings.rg_lattice_size, args.outdir)

    print(f"\nDone. Figures saved in {args.outdir}/")
    print(HOW_TO_READ)
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
