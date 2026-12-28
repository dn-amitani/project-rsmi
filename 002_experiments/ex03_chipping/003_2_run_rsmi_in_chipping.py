#!/usr/bin/env python3
"""
RSMI-NE による非平衡「チッピング・凝集模型」の相転移検出
（Gökmen+ 2021, Sec. IV / Fig. 12 の再現。設計書: 003_0_code_design.md）

  STEP 1  非平衡定常状態のサンプリング（ランダム逐次更新 MC、numba 推奨）+ 定常性チェック
  STEP 2  リング上の (V, B, E) の切り出し（E = 系の残り全部）+ 入力前処理
  STEP 3  RSMI-NE：フィルタ Λ・閾値 b・critic を InfoNCE 最大化で学習し、
          I_soft（学習中の EMA）と I_hard（(Λ,b) 固定・新規 critic・テストデータ）を記録
  STEP 4  対照フィルタ（質量平均・decimation・交互符号・ランダム）との比較、アブレーション A1–A6

実行例（ex03_chipping/ で実行。--outdir の既定はこのファイルと同じディレクトリの out/）:
    python 003_2_run_rsmi_in_chipping.py --quick --outdir out/rsmi_quick   # 動作確認（数分）
    python 003_2_run_rsmi_in_chipping.py --outdir out/rsmi_default         # DEFAULT（CPU で 1〜2 時間程度）
    python 003_2_run_rsmi_in_chipping.py --preset paper                    # 論文規模（数時間）
    python 003_2_run_rsmi_in_chipping.py --ablation A1,A5                  # アブレーション指定
"""

import argparse
import dataclasses
import os
import time

import matplotlib.pyplot as plt
import numpy as np
import torch

from rsmi.chipping import HAVE_NUMBA
from rsmi.config import CHIPPING_PRESETS, LOG2, W_C
from rsmi.experiment_chipping import (
    condensate_mi_bound,
    run_ablation,
    run_rsmi_at_w,
    save_results_csv,
    step1_simulate,
    step3_scan_w,
    step4_compare_controls,
)
from rsmi.plots_chipping import (
    plot_ablation,
    plot_controls,
    plot_filters,
    plot_mass_distribution,
    plot_observables,
    plot_rsmi_vs_w,
    plot_training,
)

ABLATION_DESCRIPTIONS = {
    "A1": "buffer width L_B",
    "A2": "block size L_V",
    "A3": "number of coarse-grained variables |H|",
    "A4": "input transforms",
    "A5": "E = rest of system vs finite shell",
    "A6": "system size L",
    "A7": "coarse-grained variable h: binary vs non-negative integer",
}

HOW_TO_READ = """
How to read the results
-----------------------
* fig12a: w=0.02 exponential decay, w~1/3 pure power law (~m^-5/2),
          w=5 power law + condensate bump near m ~ L (paper Fig. 12a).
* fig12b: low-w plateau (~0.14 nats in the paper, from total-mass conservation, §8.1),
          a maximum near w_c = 1/3 (finite-size shifted to 0.33-0.40), a different plateau
          in the condensed phase. I_hard (L_V=8) is bounded by the single-condensate I(V:E)
          (dotted line, §8.2) deep in the condensed phase; compare with I_soft and ablation A2.
* fig_filters: nearly uniform lambda (uniformity ~ 1) at every w
          -> the optimal coarse-graining is the average mass in V (paper Sec. IV).
* fig_filter_comparison: mass averaging ~ learned > decimation / alternating / random.
"""


def parse_list(text: str | None, cast=float):
    return None if text is None else [cast(x) for x in text.split(",") if x.strip()]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RSMI-NE on the 1D chipping-aggregation model")
    parser.add_argument("--quick", action="store_true", help="--preset quick と同じ")
    parser.add_argument("--preset", choices=list(CHIPPING_PRESETS), default="default")
    parser.add_argument("--outdir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "out"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", choices=["cpu", "cuda"], default=None,
                        help="既定: cuda があれば cuda、なければ cpu")
    parser.add_argument("--w-grid", default=None, help="例: 0,0.1,0.33,1")
    parser.add_argument("--n-seeds", type=int, default=None)
    parser.add_argument("--no-cache", action="store_true", help="MC 配位のキャッシュを使わない")
    parser.add_argument("--ablation", default=None, help="例: A1,A5（A1〜A7）")
    parser.add_argument("--skip-controls", action="store_true", help="対照フィルタ比較を省略")
    parser.add_argument("--paper-arch", action="store_true", help="critic を論文の構造にする")
    parser.add_argument("--v-transform", choices=["linear", "log1p"], default=None)
    parser.add_argument("--e-transform", choices=["linear", "log1p"], default=None)
    parser.add_argument("--h-type", choices=["binary", "integer"], default=None,
                        help="粗視化変数 h：binary（±1、既定）| integer（0..h_max の非負整数）")
    parser.add_argument("--h-max", type=int, default=None,
                        help="--h-type integer の上限 M（既定：総質量 ρL）")
    parser.add_argument("--show", action="store_true", help="図を画面に表示する")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    settings = CHIPPING_PRESETS["quick" if args.quick else args.preset]
    overrides = {}
    if args.w_grid is not None:
        overrides["w_grid"] = tuple(parse_list(args.w_grid))
    if args.n_seeds is not None:
        overrides["n_seeds"] = args.n_seeds
    if args.paper_arch:
        overrides["paper_arch"] = True
    if args.v_transform:
        overrides["v_transform"] = args.v_transform
    if args.e_transform:
        overrides["e_transform"] = args.e_transform
    if args.h_type:
        overrides["h_type"] = args.h_type
    if args.h_max is not None:
        overrides["h_max"] = args.h_max
    settings = dataclasses.replace(settings, **overrides)

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.outdir, exist_ok=True)
    cache_dir = os.path.join(args.outdir, "cache")
    use_cache = not args.no_cache
    if not args.show:
        plt.switch_backend("Agg")
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    start = time.time()

    n_e = settings.L - settings.block_size - 2 * settings.buffer_width
    print("=" * 72)
    print(f"RSMI-NE on the 1D chipping-aggregation model (rho={settings.rho}, w_c=1/3)")
    print(f"  L={settings.L}, chains={settings.n_chains}, configs/w={settings.n_samples}, "
          f"L_V={settings.block_size}, L_B={settings.buffer_width}, "
          f"E={'rest of system' if settings.env_width is None else f'shell {settings.env_width}'} "
          f"(n_e={n_e if settings.env_width is None else 2 * settings.env_width})")
    h_str = "binary (+-1)" if settings.h_type == "binary" else \
        f"integer (0..{settings.h_max if settings.h_max is not None else round(settings.rho * settings.L)})"
    print(f"  coarse-grained variable h = {h_str}")
    print(f"  w grid = {list(settings.w_grid)},  seeds/w = {settings.n_seeds},  device = {device},  "
          f"MC backend = {'numba' if HAVE_NUMBA else 'numpy (slow! pip install numba)'}")
    print(f"  single-condensate bound I(V:E) = "
          f"{condensate_mi_bound(settings.L, settings.block_size, settings.buffer_width):.3f} nats")
    print("=" * 72)

    # --- STEP 1：Fig. 12a 用の質量分布 ---
    print("\n[1] Steady-state sampling for Fig. 12a")
    stats_12a = [step1_simulate(settings, w, args.seed, cache_dir, use_cache)[1]
                 for w in settings.fig12a_w]
    print(f"    saved {plot_mass_distribution(stats_12a, args.outdir)}")

    # --- STEP 1〜3：w スキャン ---
    print("\n[2+3] w scan: sampling -> (V,B,E) -> RSMI-NE (I_soft and conservative I_hard)")
    controls_w = [] if args.skip_controls else list(settings.control_w_grid)
    results, kept = step3_scan_w(settings, args.seed, cache_dir, use_cache, device,
                                 keep_data_for=controls_w)
    csv_path = os.path.join(args.outdir, "rsmi_vs_w.csv")
    save_results_csv(results, csv_path)
    print(f"\n    saved {csv_path}")
    for path in (
        plot_rsmi_vs_w(results, args.outdir, settings.L, settings.block_size, settings.buffer_width),
        plot_filters(results, args.outdir),
        plot_training(results, args.outdir),
        plot_observables([r.stats for r in results], args.outdir),
    ):
        print(f"    saved {path}")

    # --- STEP 4：対照フィルタ ---
    if controls_w:
        print("\n[4] Control filters")
        controls = {}
        by_w = {r.w: r for r in results}
        for w in controls_w:
            match = next((x for x in by_w if abs(x - w) < 1e-9), None)
            if match is None:
                configs, stats = step1_simulate(settings, w, args.seed, cache_dir, use_cache)
                result, data = run_rsmi_at_w(w, configs, stats, settings, args.seed, device)
            else:
                result, data = by_w[match], kept[match]
            controls[w] = step4_compare_controls(result, data, settings, args.seed + 1, device)
        print(f"    saved {plot_controls(controls, args.outdir)}")

    # --- アブレーション ---
    for name in parse_list(args.ablation, str) or []:
        name = name.strip().upper()
        ablation = run_ablation(name, settings, args.seed, cache_dir, use_cache, device)
        print(f"    saved {plot_ablation(name, ablation, args.outdir, ABLATION_DESCRIPTIONS[name])}")

    # --- まとめ ---
    rows = [r.row() for r in results]
    print("\n[Summary]  w     I_hard_max  I_soft_max  uniformity")
    for row in rows:
        print(f"         {row['w']:.3f}   {row['I_hard_max']:.4f}      {row['I_soft_max']:.4f}      "
              f"{row['uniformity']:.3f}")
    peak = max(rows, key=lambda r: r["I_hard_max"])
    print(f"  I_hard peak at w = {peak['w']:.3f} ({peak['I_hard_max']:.3f} nats; w_c = {W_C:.3f}, "
          f"log 2 = {LOG2:.3f})")
    not_relaxed = [r["w"] for r in rows if not r["halves_ok"] or r["merge_ok"] is False]
    if not_relaxed:
        print(f"  WARNING: stationarity checks failed for w = {not_relaxed} "
              "(see logs; increase n_burn_in)")
    print(f"\nDone in {time.time() - start:.0f}s. Outputs saved in {args.outdir}/")
    print(HOW_TO_READ)
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
