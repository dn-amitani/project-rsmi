# 設計書：RSMI-NE による非平衡「チッピング・凝集模型」の相転移検出（Gökmen+ 2021, Sec. IV / Fig. 12 の再現）

対象論文: D. E. Gökmen, Z. Ringel, S. D. Huber, M. Koch-Janusz,
"Symmetries and phase diagrams with real-space mutual information neural estimation", arXiv:2103.16887 (2021)
参照実装: [002_run_2d_ising_sampling.py](../ex02_2d_ising/002_run_2d_ising_sampling.py) と [rsmi/](../rsmi/)（2 次元イジング版。本実験でも `rsmi/` をそのまま拡張・再利用する）

---

## 0. 目的とゴール

| ID | 再現対象 | 論文での記述 | 合格基準（定性的） |
|----|----------|--------------|--------------------|
| G1 | **Fig. 12a**：1 サイトの質量分布 p(m) | w=0.02 で指数減衰、w=0.33 で純べき、w=5 でべき + m≈L 付近の凝縮ピーク | 3 つの w で形状が区別できる（log-log 図） |
| G2 | **Fig. 12b**：最適 RSMI I_Λ(H:E) の w 依存性 | L=256, L_B=8。低 w 側・凝縮相側で異なる値に飽和し、転移点 w_c≈1/3 付近でわずかなピーク（論文実測：w=0.02 で ~0.14、w=0.40 で最大 ~0.58、w=1.00 で ~0.46 nats） | 低 w で ~0.14 nats、転移点付近（有限サイズシフト込みで w≈0.33〜0.40）でピークを再現。**注**：L_V=8 の保守的テスト評価 `I_hard` では強凝縮側の理論上限が下がるため（§8.2）、大 w 側は 0.1〜0.3 nats への低下も許容し、論文値 ~0.46 nats との対応は L_V 感度解析（A2）と `I_soft`/`I_hard` 比較（§5.3）で確認 |
| G3 | 最適フィルタ Λ の形 | 「すべての w で最適な粗視化は V 内の質量の平均」 | 学習した Λ がほぼ一様（同符号・同程度の重み） |

DL フレームワークは **PyTorch**（既存実装と同じ）。CPU のみで数十分〜数時間で回る規模を標準設定とする。

---

## 1. 物理モデル：1 次元チッピング・凝集模型（論文 Eq. 23–24, Ref. 44）

### 1.1 ダイナミクス
周期境界の 1 次元格子 i = 0..L-1、各サイトに非負整数の質量 m_i。総質量 Σ m_i = ρL（**保存量**）、標準は ρ = 1。

微小時間 Δt で各サイト i に対し:

* **チッピング**（率 1）：m_i > 0 なら単位質量 1 個を **ランダムに選んだ片側の隣** i±1 へ移す（m_i=0 なら何もしない）
* **凝集**（率 w）：m_i の全質量を **ランダムに選んだ片側の隣** i±1 へ移し、m_i ← 0

> 論文の式は「m_{i±1} ↦ m_{i±1}+1」と書かれているが、質量保存のため「左右どちらか一方」と解釈する（Ref. 44 の対称版）。

### 1.2 率の規約と転移点（設計上の重要事項）
Ref. 44 系の文献は「凝集率 1・チッピング率 w」の規約で臨界密度 ρ_c(w)=√(w+1)−1 を与える。本設計（論文 Eq. 23–24 の規約：チッピング率 1・凝集率 w）に変換すると

```
ρ_c(w) = sqrt(1/w + 1) − 1     ⇒  ρ = 1 での転移点  w_c = 1 / ((1+ρ)^2 − 1) = 1/3
```

これは論文 Fig. 12 の灰色縦線（w ≈ 0.33）と一致する。
**事前検証（本設計作成時に実施）**：L=128, 64 チェーン, 1500 スイープの簡易シミュレーションで

| w | p(0) | p(1) | ⟨max m⟩/L |
|---|------|------|-----------|
| 0.00 | 0.496 | 0.254 | 0.056 |
| 0.33 | 0.643 | 0.184 | 0.165 |
| 1.00 | 0.787 | 0.122 | 0.378 |
| 5.00 | 0.930 | 0.039 | 0.652 |

* w=0 で p(m) = (1/2)^{m+1}（幾何分布）を確認 → 定常状態は**積測度**（ゼロレンジ過程）。
* w が大きいほど最大サイト質量（凝縮体）が L のオーダーに成長することを確認（熱力学極限の凝縮分率 1−ρ_c/ρ より小さいのは有限サイズ・緩和不足のため → §3.3）。

### 1.3 時間更新の実装方式
**ランダム逐次更新（連続時間の離散化）**を採用：

```
1 試行: サイト i を一様に選ぶ → 確率 1/(1+w) でチッピング、w/(1+w) で凝集 → 方向 ±1 を等確率で選ぶ
1 スイープ = L 試行（物理時間 Δt_sweep = 1/(1+w)）
```

並列更新（全サイト同時）は衝突処理が必要でダイナミクスが変わるため採用しない。

---

## 2. 全体アーキテクチャ

002（2 次元イジング）と同じ `002_experiments/` の下の `ex03_chipping/` に置き、**共有パッケージ [rsmi/](../rsmi/) を拡張して再利用**する（`rsmi_neq/` のような複製パッケージは作らない）。

```
002_experiments/
├── pyproject.toml               ← rsmi/ を編集可能インストールする設定（各 ex0*/ から import rsmi できるようにする）
├── ex02_2d_ising/
│   ├── 002_run_2d_ising_sampling.py ← 002 の入口（回帰確認に使う。変更しない）
│   └── out/                     ← 002 の出力（回帰確認の基準）
├── ex03_chipping/
│   ├── 003_0_code_design.md     ← 本書
│   ├── 003_1_*.py, 003_1_dynamics_guide.md ← ダイナミクスの可視化（§3.5）と物理チェック。RSMI の学習はしない
│   ├── 003_2_run_rsmi_in_chipping.py ← RSMI の入口（引数解析・STEP 実行・図保存）。002_run_2d_ising_sampling.py と同じ構成
│   ├── 003_2_rsmi_guide.md      ← RSMI の実行方法と結果の読み方
│   └── out/                     ← 生成物（.gitignore 対象: cache/*.npz, PNG, CSV）
├── rsmi/
│   ├── __init__.py
│   ├── config.py                ← 【拡張】ChippingSettings と QUICK / DEFAULT / PAPER の 3 プリセットを追加
│   ├── dataset.py               ← 【拡張】Geometry1D・extract_v_e_pairs_1d を追加
│   │                               【拡張済】入力前処理 transform_inputs / FeatureStandardizer
│   ├── model.py                 ← 【拡張済】CoarseGrainer に use_bias / init_bias
│   ├── training.py              ← 【拡張済】ε スケジュール Eq.(B9)・EMA・バイアス・critic 構造・device
│   ├── chipping.py              ← 【新規】MC シミュレータ（make_initial_state / advance / run_trajectory / simulate_chipping。ising.py に相当）
│   ├── experiment_chipping.py   ← 【新規】003 の STEP 1〜4（experiment.py に相当）
│   ├── plots_chipping.py        ← 【新規】Fig.12a/b 相当 + 補助図 + ダイナミクス図 V1〜V5（§3.5。plots.py に相当）
│   └── ising.py, rg.py, experiment.py, plots.py   ← 002 専用（変更しない）
└── tests/
    └── test_chipping.py         ← 物理・幾何の最小テスト（§9）
```

### 2.1 既存実装との関係（再利用方針）
* [model.py](../rsmi/model.py) の `CoarseGrainer`（Gumbel-sigmoid による二値 h）と `SeparableCritic`（f(h,e)=u(h)·w(e)）、[training.py](../rsmi/training.py) の `infonce_loss` / `train_rsmi` / `evaluate_infonce` は**系に依存しない**（入力は (サンプル数, n_v) と (サンプル数, n_e) のテンソルのみ）。
* `rsmi/` は `002_experiments/pyproject.toml` で `.venv` に編集可能インストールしてあるので、入口スクリプトは `from rsmi.xxx import ...` でそのまま import できる。**コピーせず、元のモジュールに後方互換な引数を追加して拡張**する。
* 後方互換の約束：**追加引数はすべて既定値で 002 と同じ挙動・同じ乱数消費**にする（例：バイアスは乱数を使わずに 0 で初期化）。

| # | 拡張内容 | 場所 / 引数 | 状態 |
|---|----------|-------------|------|
| 1 | 粗視化にバイアス項・符号揃え・閾値単独学習（§6.2） | `CoarseGrainer(use_bias=False, init_bias=0.0)`, `train_rsmi(use_bias=..., init_bias=..., learn_bias=None)`, `model.align_sign(weights, bias=None)` | 済 |
| 2 | Gumbel 温度スケジュール Eq.(B9) `ε_t = max(ε_min, ε_max·exp(−r t))` | `train_rsmi(temperature_schedule="anneal"\|"paper", temperature_start=ε_max, temperature_end=ε_min, temperature_decay_rate=r)`、関数 `gumbel_temperature_paper` | 済 |
| 3 | I_NCE の指数移動平均（論文の「maximal RSMI = 移動平均」） | `TrainingHistory.i_nce_ema`（`ema_alpha`）、関数 `exponential_moving_average` | 済 |
| 4 | 入力前処理（§4.3）をモデルの外で行う | `dataset.transform_inputs(kind="linear"\|"log1p", scale=1.0, shift=0.0)`, `dataset.FeatureStandardizer` | 済 |
| 5 | `device` 引数（cuda があれば使用、なければ CPU） | `train_rsmi(device=None)`（None なら V と同じ）、`evaluate_infonce` はモデルのデバイスに合わせる | 済 |
| 6 | critic 構造の切替（論文値 32 ユニット×2, 埋め込み 8） | `train_rsmi(critic_kwargs=dict(embed_dim, hidden_h, hidden_e))` | 済 |
| 7 | λ の初期化スケール（§4.3） | `train_rsmi(init_scale=0.5)` | 済 |
| 8 | 1D 窓の幾何と切り出し（§4） | `dataset.Geometry1D`, `dataset.extract_v_e_pairs_1d` | 済 |
| 9 | 出力 k 次元の粗視化（A3） | `CoarseGrainer(n_h=1)`, `train_rsmi(n_h=1)` | 済 |
| 10 | エポック単位の収束判定 Eq.(B10, B11) | `train_rsmi(steps_per_epoch, convergence_tol, convergence_alpha=0.5, min_steps)` | 済 |
| 11 | 検証データによる critic の早期打ち切り（§5.3） | `train_rsmi(validation=(V_val, E_val), validate_every)`（最良時点の重みを復元） | 済 |
| 12 | 非負整数の粗視化変数 h（§5.4、A7） | `CoarseGrainer(n_levels=None, level_offset, level_scale, ordinal_form="quadratic"\|"free")`, `train_rsmi(n_levels=..., ...)`, `model.ordinal_bias_init`, `model.align_ordinal` | 済 |

* **回帰確認（rsmi/ を変更するたびに必須）**：`ex02_2d_ising/` で
  `python 002_run_2d_ising_sampling.py --outdir /tmp/002_check` を実行し、図 6 枚が [ex02_2d_ising/out/](../ex02_2d_ising/out/) と**ピクセル単位で一致**すること、ログ（I_NCE・λ・結合定数）が経過秒数以外一致することを確認する（002 は CPU・シード固定で決定論的。拡張 1〜7 と 12 の実装後に一致を確認済み）。

---

## 3. STEP 1：非平衡定常状態のサンプリング（`chipping.py`）

### 3.1 API
```python
def simulate_chipping(
    L: int, w: float, rho: float,
    n_chains: int,            # 独立チェーン数 R（ベクトル化の軸）
    n_burn_in: int,           # 捨てるスイープ数
    n_samples_per_chain: int,
    n_thin: int,              # 保存間隔（スイープ）
    rng: np.random.Generator,
    init: str = "uniform",    # "uniform"(m_i=ρ) | "condensate"(1サイトにρL集中) | "random"(多項分布)
) -> np.ndarray:              # (n_chains * n_samples_per_chain, L), int32
```

### 3.2 実装方針と緩和時間の見積り
* **チェーン方向にベクトル化**：R 本の独立チェーンを `m.shape == (R, L)` で持ち、1 試行ごとに R 本同時に `(サイト, 操作, 方向)` を乱数で決めて fancy indexing で更新。チェーン間で衝突しないので正しい。
  * 乱数は 1 スイープ分（L×R）をまとめて生成してからループ（Python オーバーヘッド削減）。
* **凝縮相の粗大化（合体）時間スケール**：Eq. (24) では凝縮体全体が 1 スイープ（= L 試行）あたり確率 `w/(1+w)` で隣へランダムウォークする。周期格子 L 上で距離 L/2 離れた最後の 2 個の凝縮体が合体するまでの平均スイープ数は
  ```
  τ_coal ≈ (L^2 / 8) · (1 + w) / w   スイープ
  ```
  であり、L=256 では w=1.0 で **約 16,400 スイープ**、w=0.40 で **約 28,700 スイープ**を要する（数千スイープでは複数クラスタが残った緩和途中の状態になる）。
* **高速化（numba を標準推奨）**：L=256 で `n_burn_in >= 40,000` スイープを実用時間（1 w あたり数秒）で回すため、`numba` の `@njit` 版内側ループ（チェーン×試行の二重ループ）を標準推奨とする（requirements に追記。未導入環境では numpy 版へフォールバックし、長いスイープ数に対する所要時間の注意を表示する）。
* 生成配位は `out/cache/chipping_L{L}_w{w:.3f}_seed{seed}.npz` にキャッシュ（再実行時に再利用）。

### 3.3 定常性・相関時間のチェック（ログ出力）
* 観測量：`p(0)`, `⟨max_i m_i⟩/L`（凝縮体分率）, 2 点相関 C(r)=⟨m_i m_{i+r}⟩−ρ²
* **2 初期条件からの合流チェック（凝縮相の緩和不足対策）**：粗大化は `⟨max m⟩ ~ t^{1/2}` と遅いため、単一初期状態の後半 2 区間比較だけでは未緩和を見逃しやすい。w > 0.3 では `init="uniform"`（下からの粗大化）と対照用の少数チェーン `init="condensate"`（上からの蒸発緩和）の双方で `⟨max_i m_i⟩/L` と `p(0)` を比較し、burn-in 終了時点で両者が統計誤差内で合流していることを自動チェックして未合流なら警告を出す（低 w 側は後半 2 区間の一致チェックで十分）。
* `n_thin` は `max m` の自己相関時間 τ_int の 2 倍以上を推奨（ログに τ_int を表示）。

### 3.4 サンプル数
| プリセット | L | R | n_burn_in（w < 0.3 / w ≥ 0.3） | 保存配位数 / w | w の点数 |
|---|---|---|---|---|---|
| QUICK | 64 | 64 | 1 000 / 3 000 | 1 000 | 5 |
| DEFAULT | 256 | 128 | 5 000 / 40 000 | 8 000 | 13 |
| PAPER | 256 | 256 | 10 000 / 80 000 | 20 000 | 16 |

w グリッド（DEFAULT）：`[0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.33, 0.36, 0.4, 0.5, 0.8, 1.0]`
（論文 Fig. 12b の点の配置にならい、w_c=1/3 近傍を密にする）

### 3.5 ダイナミクスの可視化（別スクリプト `003_1_visualize_chipping_dynamics.py`）

目的：学習用の配位（時間的に間引いた定常サンプル）だけでは見えない「系が時間とともにどう動くか」を目で確認する。特に次の 3 点を確かめる。
(a) 低 w では質量が平らに揺らぐだけ、高 w では凝縮体がランダムウォークしながら合体していく、という相の違い
(b) §3.2 の合体時間 τ_coal の見積りが妥当か
(c) §3.3 の「2 つの初期条件からの合流」が実際に起きているか

#### 3.5.1 RSMI 本体と分ける理由
* RSMI 側は「定常状態から間引いたサンプル」を大量に作ってキャッシュする。可視化側は「1〜数本のチェーンの時系列全体」を細かく記録する。必要なデータの形が違う。
* 可視化は学習を伴わず数十秒で終わる。RSMI の実行（数十分〜数時間）とは独立に、何度でも試せるようにする。
* キャッシュ（`out/cache/`）には読み書きしない。乱数シードも RSMI 側とは独立にする。

#### 3.5.2 シミュレータ側の共通化（`rsmi/chipping.py`）
更新規則（§1.3 のランダム逐次更新）は 1 か所だけに実装し、学習データ生成と可視化の両方から呼ぶ。

```python
def advance(
    m: np.ndarray,            # (R, L) int32。その場で書き換える
    w: float | np.ndarray,    # スカラー、または チェーンごとの (R,) 配列
    n_attempts: int,          # 試行回数（1 スイープ = L 試行）
    rng: np.random.Generator,
) -> None: ...

def run_trajectory(
    m0: np.ndarray,           # (R, L) 初期状態
    w: float | np.ndarray,
    record_times: np.ndarray, # 記録するスイープ時刻（単調増加。線形でも対数間隔でもよい）
    rng: np.random.Generator,
) -> np.ndarray:              # (len(record_times), R, L) int32

def make_initial_state(L, rho, R, kind: str, rng) -> np.ndarray   # "uniform" | "condensate" | "random"
```
* `simulate_chipping`（§3.1）は内部で `make_initial_state` と `advance` を呼ぶだけにする。初期状態を作る処理と更新処理は、学習データ生成と可視化で完全に同じものになる。
* `w` にチェーンごとの配列を渡せるようにする。こうすると、図で比べたい複数の w（例：0.05, 1/3, 1.0, 5.0）を **1 回のベクトル化した実行**でまとめてシミュレーションできる。
* `n_attempts` を試行単位にしておくと、ミクロ表示（下の V4）で `n_attempts=1` を繰り返し、1 回の動きごとの変化を取り出せる。イベントログ用の別実装は不要になる。
* numba 版の内側ループ（§3.2）も `advance` の中に置く。

#### 3.5.3 図・動画の仕様（出力先 `out/dynamics/`）
| ID | ファイル | 内容 | 何が見えるか |
|----|----------|------|--------------|
| V1 | `kymograph_short.png` | 時空図。横軸がサイト i、縦軸が時間（最初の約 500 スイープを毎スイープ記録）、色が log1p(m_i)。w ごとにパネルを横に並べる | 初期の一様状態から、低 w では平らな揺らぎ、高 w では小さな塊が生まれて動き始める様子 |
| V2 | `kymograph_long.png` | V1 と同じ形式で、長時間（例：40,000 スイープ）を対数間隔で約 1,000 時刻だけ記録。縦軸は対数時間 | 凝縮体の軌跡が合流して本数が減っていく粗大化。最後の 1 本になる時刻と τ_coal（§3.2）の比較 |
| V3 | `observables_vs_time.png` | ⟨max_i m_i⟩/L、p(0)、凝縮体の数（m_i ≥ m_th のサイト数）の時系列。横軸は対数時間。init="uniform" と "condensate" を重ねて表示し、R 本のチェーンで平均 ± 標準誤差を取る。t^{1/2} の補助線と τ_coal の縦線を引く | §3.3 の合流チェックを目で確認する。両曲線が合流した時刻 ≤ n_burn_in なら OK |
| V4 | `micro_steps.png` | L=24、w=1 程度、R=1 で、1 試行ごとの状態を棒グラフで十数コマ並べる。動いたサイトを色付けし、「chip（1 個だけ移動）」か「aggregate（全量移動）」かを、状態の差分から判定して注記する | Eq. (23)–(24) の更新規則そのもの（質量保存、片側への移動）の確認 |
| V5 | `anim_w{w}.gif`（任意、`--gif`） | 1 本のチェーンについて、各サイトの質量 m_i の棒グラフを時間とともに描き直すアニメーション。縦軸は log1p(m)、時刻と ⟨max m⟩/L をタイトルに表示 | 凝縮体が動き回り、合体する様子を直感的に見る |

* 描画は matplotlib だけで行う。GIF は `matplotlib.animation.PillowWriter` を使い、ffmpeg は不要にする（Pillow は matplotlib の依存として入っている）。
* 色のスケールは w ごとに変えず、全パネル共通の `log1p(m)` の範囲 [0, log1p(L)] に固定する。相の違いを色の濃さで公平に比べるため。
* メモリ：L=256、R=8、記録時刻 1,000 で 256×8×1000×4 B ≈ 8 MB 程度なので問題ない。

#### 3.5.4 CLI
```bash
cd 002_experiments/ex03_chipping
python 003_1_visualize_chipping_dynamics.py --quick                 # L=64, 3,000 スイープ, w=0.05,1/3,1.0,5.0（数秒〜十数秒）
python 003_1_visualize_chipping_dynamics.py                         # L=256, 40,000 スイープ（numba 推奨）
python 003_1_visualize_chipping_dynamics.py --w 0.1,0.4 --gif --show
# 共通: --L, --rho, --sweeps, --chains R, --seed, --outdir（既定 out/dynamics）
```

---

## 4. STEP 2：(V, B, E) の切り出し（`dataset.py`）

### 4.1 1 次元の幾何
```
リング上:  ... E | B (L_B) | V (L_V) | B (L_B) | E ...
```
```python
class Geometry1D:
    L: int; block_size: int  # L_V
    buffer_width: int        # L_B（論文: 8）
    env_width: int | None    # None = 「系の残り全部」を E とする（論文の定義, デフォルト）
                             # 整数 = V の両側に幅 env_width の E だけを使う（アブレーション用）
    n_v, n_e
```
* デフォルト：**L_V = 8, L_B = 8, E = 残り全サイト（n_e = 256 − 8 − 16 = 232）**
  * 論文は L_V を明示していないため 8 を既定とし、**{4, 8, 16, 32, 64}** を感度解析（§7, A2）。特に凝縮相の飽和値（§8.2）は L_V/L に強く依存するため広めに振る。
  * 論文 Appendix B の Table I では 2D 系に有限の環境幅 L_E（10, 4）を指定しているが、1D の本系で `env_width=None`（n_e=232）としたときの w=0 の保存則由来 MI 見積り（~0.11〜0.13 nats, §8.1）が Fig. 12b の低 w 値（0.138 nats）と定量的に一致するため、本実験では「系の残り全部」を既定とする。

### 4.2 切り出し
* 並進対称性を使い、1 配位から `n_windows` 個のランダムなオフセット s を選んで `np.roll(config, −s)` 相当のインデックスで V・E を取る（周期境界）。
* **反転対称性**（左右対称なダイナミクス）でデータ拡張可能（オプション、既定 off）。
* 同一配位由来の窓が同じミニバッチに入ると InfoNCE の負例が独立でなくなるため、**全体シャッフル**＋「1 配位あたり n_windows を小さめ（≤4）」にする。
* 学習 / 検証 / テスト分割は**配位単位**で行う（窓単位で分けると同じ配位がリークする）。実装では同じチェーンの時間的に近い配位どうしも似ているため、**チェーン単位**（テスト 20%、検証 10%）で分ける。

### 4.3 入力前処理（整数・重い裾の質量への対応）
イジング（±1）と違い、質量は 0〜L の非負整数で、凝縮相では O(L) の外れ値が出る。

| 入力 | 既定の変換 | 理由 |
|------|------------|------|
| V → 粗視化 Λ·v + b | `(m − ρ) / ρ`（平均引き線形変換） | 線形性を保って「最適フィルタ = V 内質量の平均」という Λ の解釈を維持しつつ、入力をゼロ平均化して初期値 `init_bias=0` が平均質量閾値 Σm = ρL_V に対応するようにし、学習初期の sigmoid 飽和を防ぐため |
| E → critic | `(m − ρ)/ρ` を特徴ごとに標準化（学習データの平均・標準偏差） | 低 w の RSMI を担う保存則の信号は Σ_E に**線形**に乗るため（§8.1）。標準化で凝縮体の巨大値による発散も抑えられる |

* 変換は `rsmi.dataset.transform_inputs`（V 側は `kind="linear", scale=rho, shift=rho`）および `FeatureStandardizer`（標準化の統計量は学習データのみから求める）で行い、`--v-transform {linear,log1p}` / `--e-transform {linear,log1p}` で切替可能にし、アブレーション（A4）で結果の頑健性を確認。
* 粗視化側を linear にしても sigmoid が飽和するだけで数値的には安全。初期化スケールは `train_rsmi(init_scale=0.5 / sqrt(L_V))` 程度に下げる。
* **実装時の検証結果（E の既定を log1p → linear に変更した根拠）**：L=256・DEFAULT 設定、1 シードで I_hard を比較すると、E=log1p では w=0.05 で 0.017、w=1.0 で ≈0 nats（フィルタも非一様）、E=linear では 0.057 / 0.037 nats（フィルタはほぼ一様）。Σ_E だけを入力した critic では 0.107 nats となり、plug-in 推定 I(H;Σ_E)=0.109 nats（閾値 Σm≥9）とも一致したので、評価の仕組み自体は正しい。log1p だと Σ_E の線形構造が崩れ、critic が保存則の信号を学習できずに訓練データを暗記してしまう。

---

## 5. STEP 3：RSMI-NE 本体（`rsmi/model.py`, `rsmi/training.py` を拡張して利用）

### 5.1 ネットワーク
```
v ∈ R^{L_V} ──[Λ: 線形 1 層 + バイアス, 出力 1]──> logit ──[Gumbel-sigmoid(ε)]──> h ∈ (−1,1)  (評価時は h=±1)
e ∈ R^{n_e} ──[MLP_e: n_e→128→128→16, ReLU]──┐
h ──────────[MLP_h: 1→32→32→16, ReLU]────────┴─> F_ij = u(h_i)·w(e_j)   (K×K 点数行列)
I_NCE = log K − CrossEntropy(F, diag)
```
* **H は 1 成分の二値**（|H|=1）。根拠：Fig. 12b の最大値 ≈0.58 nats < log 2 = 0.693 nats で、1 ビットに収まる。|H|=2 は感度解析（A3）で確認。非負整数の h（`--h-type integer`）は §5.4、A7 で比較する。
* critic の埋め込み次元・隠れ層は論文（32 ユニット×2, 埋め込み 8）より大きめの既存設定を既定とする（論文も「結果はアーキテクチャに鈍感」と記述）。`--paper-arch` で論文値に切替（`train_rsmi(critic_kwargs=dict(embed_dim=8, hidden_h=32, hidden_e=32))`）。

### 5.2 学習（論文 Alg. 1 / Table I, II に準拠）
| 項目 | 既定値 | 出典 |
|------|--------|------|
| 最適化 | Adam、Λ と θ を同時更新 | Sec. II.D |
| 学習率 | 5e-3（Λ・θ 共通） | Table II（「同じ学習率で効率的」） |
| バッチ K | 400 | Table II（dimer） |
| Gumbel 温度 | ε_t = max(0.1, 0.75·exp(−5e-3·t))（`temperature_schedule="paper"`） | Eq. (B9), Table I |
| エポック数 | 最大 50、収束判定 \|ΔI_epoch\| ≤ 1e-3（EMA 平滑化 α=0.5） | Eq. (B10, B11) |
| 乱数シード | 各 w で n_seeds=5 本の独立学習 | 「maximal RSMI」= ラン間の最大値 |

* `log K = log 400 ≈ 5.99 nats ≫ log 2` なので InfoNCE の上限（Eq. A9）は問題にならない。
* BFGS による仕上げ（Eq. B12）は**任意機能**（`torch.optim.LBFGS` で θ 固定・Λ のみ）。既定 off。

### 5.3 RSMI の推定値（2 種類を両方記録）
1. **論文方式**：学習終盤の I_NCE（ソフト h）の指数移動平均（`history.i_nce_ema` の最後の 10% ステップの平均）
2. **保守的方式**：学習済みの **`(Λ, b)` の組を両方とも固定**し（`train_rsmi(..., learn_filter=False, init_weights=Λ, use_bias=True, init_bias=b)`）、ハード h=±1 で **critic を新規に学習**→独立なテスト配位で `evaluate_infonce` を評価。平均 ± 標準誤差。（※ `b` を渡し忘れると閾値がずれて I_hard が潰れるので注意）
   * critic（n_e=232 入力の MLP）は数百ステップで訓練データを暗記し、テスト I_NCE が大きく負になる。そこで検証チェーンの I_NCE を `validate_every`（既定 25）ステップごとに測り、**最大時点の critic を採用**する（`train_rsmi(validation=..., validate_every=...)`）。テストデータは選択に使わない。

Fig. 12b には (2) の「n_seeds 中の最大値」を主系列、(1) を補助線として両方重ねて表示し、訓練時推定とテスト評価の差も可視化する。

### 5.4 非負整数の粗視化変数（`--h-type integer`、論文外の拡張）
論文の chipping 節（Sec. IV）は H の成分数・種類を記載していない。手法としては H の値の集合は調整してよく（Sec. III.D.2「{±1}, {|0⟩,|1⟩,|2⟩}, etc.」）、
離散化しなくても同じフィルタが得られるとも述べている（Sec. III.D.1）。w=0 では p(v,e) が (Σ_V, Σ_E) だけに依存するので
**h = Σ_V m は十分統計量**で I(H:E) = I(V:E) を達成する（1 ビットでは閾値で量子化した分だけ必ず下がる）。そこで h ∈ {0, …, M} の順序付きカテゴリカルを追加した:
```
P(h = k | v) ∝ exp(k·(Λ·v) + β_k)，  β_k = b·k − κk²/2   （ordinal_form="quadratic"、既定）
          ⇔ μ = (Λ·v + b)/κ を中心とする幅 1/√κ の離散ガウス（単峰・μ について単調）
学習：Gumbel-softmax（同じ ε スケジュール）で one-hot y を緩和し h = Σ_k k·y_k、評価：Gumbel-max で整数 k をサンプル
critic 入力：(h − ρL_V)/(ρL_V)
```
* フィルタは 1 本のまま（h の分布は Λ·v だけを通して v に依存）。`self.bias = [b, log κ]`。`ordinal_form="free"` では β_k を M+1 個の自由パラメータにする（二次形とほぼ同じ結果）。
* M の既定は総質量 ρL（凝縮体が丸ごと V に入っても飽和しない）。`--h-max` で変更可。
* 初期値：β は h ≈ ρL_V + Λ·v となる二次形（κ=1）。対照フィルタは κ = mean|Λ| として h ≈ Σ_V m から始める。
* 対称性 h → M − h は (Λ, b, κ) → (−Λ, κM − b, κ)（`align_ordinal`）。
* 解釈用に CSV に `h_corr` = corr(E[h|v], Σ_V m)（テストデータ）を記録する（二値でも計算）。integer では `bias` 列は nan。
* 制約：n_h=1 のみ（A3 の |H|=2 は integer では省略）。学習サンプルが少ない Quick では、h が多値なぶん critic の暗記が Λ の向きの学習を上回り、符号の混ざった Λ が残りやすい。
* 結果（DEFAULT）：I_hard は全 w で二値の約 2 倍（0.07〜0.12 nats）。w ≤ 0.15 では Λ が一様で corr(h, Σm)=0.99。w ≳ 0.3 では Λ に負成分が混ざり、一様フィルタの対照より低い（[解説書](003_2_rsmi_guide.md) §5.8）。

---

## 6. STEP 4：実験プロトコル（`rsmi/experiment_chipping.py`）

```
for w in w_grid:
    configs = step1_simulate(w)                       # キャッシュあり
    stats[w] = 観測量（p(m), max m/L, C(r)）
    V, E   = step2_extract(configs, geom)              # 配位単位で train/test 分割 + 前処理
    for seed in range(n_seeds):
        Λ, b, hist = step3_train(V_tr, E_tr, seed)
        Λ, b = align_sign(Λ, b)                        # Λ と b を必ず同符号で反転
        I_soft = EMA(hist)
        I_hard = evaluate_fixed_filter(Λ, b, V_tr, E_tr, V_te, E_te)
    record(w, best seed の I, (Λ, b), 全シードの分布)
save CSV: out/rsmi_vs_w.csv  (w, I_soft_max, I_hard_max, I_hard_mean, I_hard_sem, bias, uniformity(Λ), ...)
```

### 6.1 フィルタの一様性の定量化（G3）
`uniformity(Λ) = |Σ_i Λ_i| / (Σ_i |Λ_i|)` ∈ [0,1]（1 = 全成分同符号）と、変動係数 `std(Λ)/|mean(Λ)|` を記録。

### 6.2 バイアス項・符号対称性・対照フィルタ（002 の STEP 3 に相当）
* **バイアス項と符号揃え**：質量は非負なので、任意の二値化境界（特に凝縮相の大質量側閾値）を表現できるよう粗視化は **`CoarseGrainer(use_bias=True)`**（`logit = Λ·v + b`）とし（002 は既定の `use_bias=False` のまま）、閾値 `c = −b` も学習する。
  * `h → −h` の対称変換は `(Λ, b) → (−Λ, −b)` なので、表示・保存・固定評価時は必ず `rsmi.model.align_sign(Λ, b)` で **`Λ` と `b` の両方に同じ符号を掛ける**（`Λ` だけ反転すると閾値の符号が逆転する）。
* **対照フィルタの評価プロトコル（閾値 `b` の単独学習）**：
  * 強凝縮相（例：w=5.0, p(0)≈0.93, L_V=8）では `0.93^8 ≈ 0.56 > 0.5` の確率でブロック内全質量が 0 になるため、「学習データの Σm の中央値」を固定閾値にすると閾値が 0 に潰れ、かつ凝縮体検出の最適閾値（大質量側）とも一致しない。
  * そこで各対照フィルタ（一様平均 mass averaging、単一サイト decimation、交互符号、ランダム）については、**フィルタ形状 `Λ` を固定したままスカラー閾値 `b` と critic だけを学習**（`train_rsmi(..., learn_filter=False, use_bias=True, learn_bias=True)`）して各フィルタ形状に対する最良の `b*` を求めた上で、学習フィルタと全く同じ保守的方式（`(Λ, b*)` 固定・新規 critic・テストデータ `evaluate_infonce`）で I(H:E) を比較する。

---

## 7. 感度解析・アブレーション（論文の記述を検証するための追加実験）

| ID | 内容 | 期待・目的 |
|----|------|-----------|
| A1 | L_B ∈ {2, 4, 8, 16} | 低 w 相の値が L_B にほぼ依存しない（保存則由来, §8）か、転移付近のピークが L_B とともに鋭くなるか |
| A2 | L_V ∈ {4, 8, 16, 32, 64} | 論文で未記載のパラメータへの依存性、特に強凝縮相の飽和値と L_V/L の関係（§8.2）を検証 |
| A3 | \|H\| ∈ {1, 2}（2 成分版は `rsmi/model.py` の `CoarseGrainer` に出力次元 `n_h`（既定 1）を追加して拡張） | 2 成分にしても I が有意に増えなければ \|H\|=1 が十分 |
| A4 | 入力前処理 linear / log1p | 結論が前処理に依存しないこと |
| A5 | **E = 残り全部 vs. 有限幅シェル（env_width=16）** | §8 の保存則寄与の切り分け |
| A6 | L ∈ {128, 256, 512} | 有限サイズ効果、ピーク位置 w*(L) → 1/3 への収束 |
| A7 | h ∈ {±1}（二値）vs. h ∈ {0..M}（非負整数、§5.4） | 1 ビットへの量子化で失う情報の大きさ。w=0 では整数 h = Σ_V m が I(V:E) に届く |

---

## 8. 物理的注意点（結果解釈のための設計上の論点）

1. **質量保存による RSMI の下駄**
   w=0 では無限系極限の定常状態は積測度（§1.2 で幾何分布を確認）なので、*局所的な*空間相関は存在しない。それでも論文 Fig. 12b は低 w（w=0.02）で 0.138 nats を示す。これは有限系の**総質量保存**（Σ_V + Σ_B + Σ_E = L）により、E を「系の残り全部」（n_e=232）とすると Σ_V と Σ_E の決定係数が `ρ^2 = n_v·n_e / ((L − n_v)(L − n_e)) ≈ 0.312` となり、二値化後の相互情報量が `I(H:E) ≈ 0.11〜0.13 nats` 残ることで定量的に説明できる。
   → 既定の E = 残り全部で論文値を再現し、A5 の有限シェル版（env_width=16 では `ρ^2 ≈ 0.005 ⇒ I ≈ 0`）で寄与を分離する。
2. **凝縮相の上限と L_V 依存性**
   強凝縮極限（`w → ∞`、全質量 L が単一サイトに凝縮）では、粗視化前の厳密な相互情報量ですら
   ```
   I(V : E) = H_2(L_V / L) − ((L_V + 2 L_B) / L) · H_2(L_V / (L_V + 2 L_B))
   ```
   で抑えられる（`H_2(p) = −p log p − (1−p) log(1−p)`）。**L=256, L_B=8, L_V=8 では `H_2(8/256) = 0.139 nats`、バッファの曖昧さを引くと `I(V:E) = 0.079 nats`** にしかならず、単一凝縮体の検出だけでは `L_V ≈ 64〜80`（`I(V:E) ≈ 0.41〜0.45 nats`）でないと 0.46 nats には届かない。
   論文 Fig. 12b が右端 w=1.0 で ~0.46 nats を示している要因としては、(i) 論文の L_V が 32〜64 程度と大きい、(ii) w=1.0 では臨界背景質量 `ρ_c(1) = √2 − 1 ≈ 0.414` が約 41% 残るうえ緩和時間次第で複数クラスタが寄与する、(iii) 論文の公式実装は train/test 分割を行わず訓練データの InfoNCE EMA（`I_soft`）を報告しており n_e=232 による正の推定バイアスが乗る、の 3 点が考えられる。本実験では §5.3（`I_soft` vs `I_hard`）、§3.3（緩和合流チェック）、A2（`L_V ∈ {4..64}`）によってこれらを明確に切り分ける。
3. **非平衡性**：アルゴリズムはハミルトニアンを使わないので変更不要。ただし定常状態への緩和（凝縮相の粗大化）が不十分だと結果が w ではなく緩和時間に依存するため、§3.3 のチェックを必須とする。

---

## 9. テスト（`002_experiments/tests/test_chipping.py`, pytest）

最小限、物理と幾何の正しさだけを確認する:
1. **質量保存**：任意の w で全スイープ後 Σ m_i = ρL
2. **w=0 の定常分布**：p(0) ≈ 1/2, p(1) ≈ 1/4（許容誤差 0.02、L=64, 小規模）
3. **窓の切り出し**：V・B・E が互いに素で、和集合が全サイト（env_width=None の場合）、周期境界を跨いでも正しい
4. **InfoNCE の健全性**：E を V と独立にシャッフルしたデータで I_NCE ≈ 0（|I| < 0.02）
5. **1 試行の更新規則**：`advance(n_attempts=1)` の前後で、変化するのは隣り合う 2 サイトだけであり、その変化は (−1, +1)（chip）か (−m_i, +m_i)（aggregate）のどちらかである。あわせて、`run_trajectory` の全記録時刻で質量が保存されていることを確認する
6. **整数の h（§5.4）**：一様な Λ = κ·1 と二次のオフセット（κ 大）で h = Σ_V m（上限 M で飽和）になること、`align_ordinal` の反転で P(h=k) が P(h=M−k) に移ること（quadratic・free の両方）

---

## 10. 出力物（`out/`）

| ファイル | 内容 |
|----------|------|
| `fig12a_mass_distribution.png` | p(m) の log-log 図（w = 0.02, 0.33, 5.0）。論文 Fig. 12a 相当 |
| `fig12b_rsmi_vs_w.png` | 最大 RSMI vs w（誤差棒・w_c=1/3 の縦線）。論文 Fig. 12b 相当 |
| `fig_filters.png` | 各 w の学習済み Λ（棒グラフ）と uniformity |
| `fig_training.png` | 代表的な w（0.1, 1/3, 1.0）の I_NCE 学習曲線（生値 + EMA）と ε スケジュール |
| `fig_ablation_*.png` | A1–A7 の結果 |
| `fig_observables.png` | ⟨max m⟩/L, p(0), C(r) の w 依存（物理側の参照） |
| `rsmi_vs_w.csv` | 数値結果一式 |
| `dynamics/*.png`, `dynamics/*.gif` | ダイナミクスの可視化 V1〜V5（§3.5）。`003_1_visualize_chipping_dynamics.py` で生成 |

---

## 11. CLI と実行時間の目安

```bash
cd 002_experiments/ex03_chipping
python 003_2_run_rsmi_in_chipping.py --quick            # 動作確認（数分）
python 003_2_run_rsmi_in_chipping.py                    # DEFAULT（numba 推奨、CPU で 1〜2 時間程度を想定）
python 003_2_run_rsmi_in_chipping.py --preset paper     # 論文規模（numba 推奨、数時間）
python 003_2_run_rsmi_in_chipping.py --ablation A1,A5   # アブレーション指定
# 共通: --seed, --outdir（既定 out）, --device {cpu,cuda}, --w-grid 0,0.1,0.33,1 --n-seeds 5 --no-cache
```

時間配分の見積り（DEFAULT, CPU）：サンプリングは numba 利用で 1 w あたり数秒〜数十秒（w≥0.3 は 40,000 スイープのため numpy のみだと十数分かかる）、学習 1 シードあたり 1〜2 分（K=400, n_e=232, 数千ステップ）× 5 シード × 13 点。

---

## 12. 実装順序（マイルストーン）

0. **（済）** `rsmi/model.py` / `rsmi/training.py` / `rsmi/dataset.py` を後方互換で拡張（§2.1 の 1〜7）→ 002 を再実行し `ex02_2d_ising/out/` と一致することを確認
1. `rsmi/chipping.py`（make_initial_state / advance / run_trajectory / simulate_chipping）+ テスト 1, 2, 5
   → `003_1_visualize_chipping_dynamics.py --quick` で V1〜V4 を出し、更新規則・相の違い・合流時刻を確認したうえで §3.4 の n_burn_in を確定
   → `fig12a` と `fig_observables` を出し、w_c≈1/3 の物理を確認
2. `rsmi/dataset.py` に Geometry1D を追加 + テスト 3
3. 拡張済みの `train_rsmi` でテスト 4（InfoNCE の健全性）
4. `rsmi/experiment_chipping.py` で単一 w の学習 → 対照フィルタ比較
5. w スキャンで `fig12b` → G2, G3 を判定
6. アブレーション A1–A6

※ `rsmi/` の共有モジュール（model / training / dataset / config）を変更したら、その都度 §2.1 の回帰確認（002 の再実行と `ex02_2d_ising/out/` との比較）を行う。

---

## 13. 未確定事項（論文に明記がなく、本設計で仮決めしたもの）

| 項目 | 仮決め | 根拠 |
|------|--------|------|
| L_V | 8（A2 で 4〜64 を走査） | 未記載。強凝縮相の厳密上限 `I(V:E)` が `L_V/L` で決まるため（§8.2）、A2 で `{4, 8, 16, 32, 64}` の依存性を確認 |
| E の範囲 | 系の残り全部 | Sec. II.A の定義「E forms the remainder of the system」および w=0 での保存則由来値（`≈0.11〜0.13 nats`）と論文値 `0.138 nats` の定量的一致（§8.1） |
| H の成分数・種類 | 1 成分の二値（`--h-type integer` で非負整数 0..M、§5.4） | Fig. 12b の値 < log 2。論文 Sec. IV に記載なし（Table I は Ising・dimer のみ） |
| 粗視化のバイアス | あり（`use_bias=True`、対照フィルタは `learn_bias=True`） | 非負の質量に対し任意の二値化閾値（特に凝縮相の大質量側閾値）を表現するため |
| 入力前処理 | V: 平均引き線形 `(m−ρ)/ρ`, E: 線形 `(m−ρ)/ρ` + 標準化（log1p は A4） | V の線形解釈を保ち、`init_bias=0` での初期飽和を防ぐため。E は保存則の信号（Σ_E）を保つため線形にする（§4.3 の検証結果） |
| 移動方向 | 左右どちらか一方を等確率 | 質量保存 |
| サンプル数・学習ステップ | §3.4, §5.2 | Table II（dimer）からの類推 |
