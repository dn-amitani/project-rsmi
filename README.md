# project-rsmi

RSMI（Real-Space Mutual Information）法で「最適な粗視化（くりこみ）写像」を探す実験コード集。
実験はすべて [002_experiments/](002_experiments/) にあり、実験ごとにディレクトリを分けている。

| 番号 | ディレクトリ | 対象 | 入口スクリプト | 解説・設計書 |
|------|--------------|------|----------------|--------------|
| 001 | [ex01_1d_ising/](002_experiments/ex01_1d_ising/) | 1 次元イジング鎖（全状態列挙による厳密計算） | `001_rsmi_1d_ising_strict.py` | `001_rsmi_1d_ising_strict.md` |
| 002 | [ex02_2d_ising/](002_experiments/ex02_2d_ising/) | 2 次元イジング模型（MC サンプリング + RSMI-NE） | `002_run_2d_ising_sampling.py` | `002_org_article.md` |
| 003 | [ex03_chipping/](002_experiments/ex03_chipping/) | 1 次元チッピング・凝集模型（非平衡、論文 Fig. 12 の再現） | `003_1_*.py`（ダイナミクス）, `003_2_run_rsmi_in_chipping.py`（RSMI） | `003_0_code_design.md`, `003_1_dynamics_guide.md`, `003_2_rsmi_guide.md` |

```
002_experiments/
├── pyproject.toml   # 共通パッケージ rsmi/ を編集可能インストールするための設定
├── rsmi/            # 002・003 が共有するパッケージ（サンプリング・モデル・学習・図）
├── tests/           # rsmi/ のテスト
├── ex01_1d_ising/
├── ex02_2d_ising/   # out/ にリポジトリ管理の図
└── ex03_chipping/   # out/ に生成物（MC キャッシュ・図・CSV。git 管理外）
```

---

## セットアップ

プロジェクト直下の仮想環境 `.venv` を使う。この `.venv` には pip が入っていないので、パッケージは `uv` で入れる。

```bash
cd project-rsmi
uv pip install --python .venv/bin/python -r requirements.txt
```

`requirements.txt` の最後の行 `-e ./002_experiments` で、共通パッケージ `002_experiments/rsmi/` が `.venv` に編集可能インストールされる（`rsmi/` を編集すれば再インストールなしで反映される）。そのため各実験のスクリプトは、どのディレクトリから実行しても `import rsmi` できる。`rsmi` だけを入れ直すときは次のようにする。

```bash
uv pip install --python .venv/bin/python -e ./002_experiments
```

以降のコマンドは、それぞれの実験ディレクトリ（`002_experiments/ex0*/`）で実行する。出力先 `--outdir` を省略したときは、カレントディレクトリではなくスクリプトのあるディレクトリが基準になる。

---

## 001：1 次元イジング鎖（厳密計算版）

### 動かし方

```bash
cd 002_experiments/ex01_1d_ising
../../.venv/bin/python 001_rsmi_1d_ising_strict.py
```

* 引数はない。設定（K=0.6、片側のバッファ 1、片側の環境 3）はスクリプト末尾の `if __name__ == "__main__":` で変える。
* 全スピン配位を列挙して確率分布を厳密に作るので、サンプリング誤差はない。数秒で終わる。
* 図は出さず、結果は標準出力にだけ表示する。

### 結果の確認の仕方

ブロック幅 b=2 と b=3 のそれぞれについて、次のように表示される。

```
=== ブロック幅 b=2, K=0.6, buffer=1, env=3x2 ===
上限 I(V:E) = 0.08338 nats
  最適化 seed=0: Λ = [  4.41 -10.  ],  I(H:E) = 0.05323
  ...
  手動 ブロックスピン(1,1): I(H:E) = 0.04856
  手動 デシメーション(1,0): I(H:E) = 0.05324
  手動 反対称(1,-1): I(H:E) = 0.00468
```

| 行 | 意味 | 確認するポイント |
|----|------|------------------|
| `上限 I(V:E)` | ブロック V 全体と環境 E の相互情報量 | 粗視化後の I(H:E) は必ずこれ以下になる |
| `最適化 seed=*` | L-BFGS-B で I(H:E) を最大化したフィルタ Λ とその値 | 初期値（seed）を変えても I(H:E) が同じ値に収束すること（Λ は符号反転や左右の入れ替えで別の形になってよい） |
| `手動 ...` | 代表的なフィルタ（多数決・デシメーション・反対称）の I(H:E) | 最適化した値は手動フィルタの最大値とほぼ同じかそれ以上、反対称フィルタはほぼ 0 になる |

* 最近接相互作用の 1 次元鎖では、遠方の E への情報は V の**端のスピン**を通じてしか伝わらない（マルコフ性）。そのため最適な Λ は**片方の端のスピンに重みが集中**し、端のスピンのデシメーション（`(1,0)`, `(1,0,0)`）と同じ I(H:E) になる。多数決より端のデシメーションが良い、というのがこの系の答え。

---

## 002：2 次元イジング模型（サンプリング + RSMI-NE）

### 動かし方

```bash
cd 002_experiments/ex02_2d_ising
../../.venv/bin/python 002_run_2d_ising_sampling.py --outdir out    # 標準設定（CPU で数分〜十数分）
../../.venv/bin/python 002_run_2d_ising_sampling.py --quick         # 動作確認用の軽量設定
../../.venv/bin/python 002_run_2d_ising_sampling.py --show          # 図を画面にも表示
```

| 引数 | 既定値 | 内容 |
|------|--------|------|
| `--outdir` | `ex02_2d_ising/rsmi_out` | 図の保存先。リポジトリに入っている結果は `ex02_2d_ising/out/` |
| `--quick` | off | 格子・サンプル数・学習ステップを減らす（`002_experiments/rsmi/config.py` の `QUICK_SETTINGS`） |
| `--seed` | 0 | 乱数シード。CPU ではシードが同じなら結果も完全に同じになる |
| `--show` | off | 図をウィンドウにも表示する |

処理は T = Tc で次の順に進み、各 STEP のログが標準出力に出る。

1. Swendsen–Wang 法による MC サンプリング
2. フィルタ Λ と critic を InfoNCE 最大化で同時に学習
3. 代表的なフィルタとの I(H:E) の比較
4. 学習したフィルタでくりこみ変換を繰り返す解析

### 結果の確認の仕方

**ログ**

| ログ | 確認するポイント |
|------|------------------|
| `[1]` の `<s_i s_i+1>` | 無限系の Tc での厳密値 0.7071 に近いこと（有限サイズのため少しずれる） |
| `[2+3]` の `learned lambda` / `normalized` | 正規化した Λ の成分がすべて 1 に近い（= 多数決のブロックスピン） |
| `[4]` の各フィルタの `I_NCE` | learned ≈ majority rule > decimation > random / checkerboard の順になる |
| `[Analysis]` の NN correlation / K | T < Tc では大きくなり、T > Tc では 0 に向かい、T = Tc ではほぼ一定 |

**図**（`--outdir` に保存される）

| ファイル | 内容 | 期待される結果 |
|----------|------|----------------|
| `fig1_training_filter.png` | I_NCE とフィルタ成分の学習曲線、学習後の Λ | Λ がほぼ等しい正の重みに収束する。情報理論の基準だけから多数決ブロックスピンを再発見する |
| `fig2_filter_comparison.png` | フィルタごとの I_NCE の棒グラフ | 学習フィルタ ≈ 多数決 > デシメーション > ランダム / 市松模様 |
| `fig3_rg_snapshots.png` | 各温度・各 RG ステップの配位のスナップショット | T<Tc は全揃い（秩序）、T>Tc はランダム（無秩序）、T=Tc は自己相似 |
| `fig4_rg_flow.png` | 最近接相関と \|磁化\| の RG フロー | T<Tc は 1 へ、T>Tc は 0 へ流れ、T=Tc はほぼ一定 |
| `fig5_critical_correlation.png` | T=Tc での各 RG ステップの相関関数 G(r) | どの RG ステップも 1 本のべき則 r^(-1/4) に乗る |
| `fig6_coupling_flow.png` | 実効結合 K の RG フローと写像 K→K' | T<Tc は K→∞、T>Tc は K→0、T=Tc は K_c 付近にとどまる（不安定固定点）。固定点は対角線 K'=K 上にある |

### 回帰確認（`rsmi/` を変更したとき）

002 は CPU・シード固定で決定論的に動く。共有パッケージ `rsmi/` を変更したら、図がリポジトリの `ex02_2d_ising/out/` とピクセル単位で一致することを確認する。

```bash
cd 002_experiments/ex02_2d_ising
../../.venv/bin/python 002_run_2d_ising_sampling.py --outdir /tmp/002_check
for f in out/*.png; do cmp -s "$f" "/tmp/002_check/$(basename "$f")" && echo "SAME $f" || echo "DIFF $f"; done
```

---

## 003：1 次元チッピング・凝集模型

設計は [003_0_code_design.md](002_experiments/ex03_chipping/003_0_code_design.md)、ダイナミクスの解説は [003_1_dynamics_guide.md](002_experiments/ex03_chipping/003_1_dynamics_guide.md)、RSMI の実行方法と結果は [003_2_rsmi_guide.md](002_experiments/ex03_chipping/003_2_rsmi_guide.md) を参照。

```bash
cd 002_experiments/ex03_chipping
../../.venv/bin/python 003_1_check_chipping_physics.py                              # シミュレータの物理チェック
../../.venv/bin/python 003_1_visualize_chipping_dynamics.py --quick                 # ダイナミクスの可視化（out/dynamics/）
../../.venv/bin/python 003_2_run_rsmi_in_chipping.py --quick --outdir out/rsmi_quick # RSMI の動作確認（数分）
```

---

## テスト

```bash
cd 002_experiments
../.venv/bin/python -m pytest tests -q
```
