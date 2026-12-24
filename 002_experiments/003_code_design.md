# 設計書：RSMI-NE による非平衡「チッピング・凝集模型」の相転移検出（Gökmen+ 2021, Sec. IV / Fig. 12 の再現）

対象論文: D. E. Gökmen, Z. Ringel, S. D. Huber, M. Koch-Janusz,
"Symmetries and phase diagrams with real-space mutual information neural estimation", arXiv:2103.16887 (2021)
参照実装: [002_run_2d_ising_sampling.py](002_run_2d_ising_sampling.py) と [rsmi/](rsmi/)（2 次元イジング版。本実験でも `rsmi/` をそのまま拡張・再利用する）

---

## 0. 目的とゴール

| ID | 再現対象 | 論文での記述 | 合格基準（定性的） |
|----|----------|--------------|--------------------|
| G1 | **Fig. 12a**：1 サイトの質量分布 p(m) | w=0.02 で指数減衰、w=0.33 で純べき、w=5 でべき + m≈L 付近の凝縮ピーク | 3 つの w で形状が区別できる（log-log 図） |
| G2 | **Fig. 12b**：最適 RSMI I_Λ(H:E) の w 依存性 | L=256, L_B=8。低 w 側・凝縮相側で異なる値に飽和し、転移点 w_c≈1/3 付近でわずかなピーク | 低 w で ~0.14 nats、w_c 付近で最大（~0.58）、大 w で ~0.46 へ下がる傾向を再現（絶対値は ±0.05 nats 程度のずれは許容） |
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

002（2 次元イジング）と同じ `002_experiments/` に置き、**共有パッケージ [rsmi/](rsmi/) を拡張して再利用**する（`rsmi_neq/` のような複製パッケージは作らない）。

```
002_experiments/
├── 003_code_design.md                  ← 本書
├── 003_run_chipping_aggregation.py     ← 入口（引数解析・STEP 実行・図保存）。002_run_2d_ising_sampling.py と同じ構成
├── 002_run_2d_ising_sampling.py        ← 002 の入口（回帰確認に使う。変更しない）
├── 002_out/                            ← 002 の出力（回帰確認の基準）
├── 003_out/                            ← 生成物（.gitignore 対象: cache/*.npz, PNG, CSV）
├── rsmi/
│   ├── __init__.py
│   ├── config.py                ← 【拡張】ChippingSettings と QUICK / DEFAULT / PAPER の 3 プリセットを追加
│   ├── dataset.py               ← 【拡張】Geometry1D・extract_v_e_pairs_1d を追加
│   │                               【拡張済】入力前処理 transform_inputs / FeatureStandardizer
│   ├── model.py                 ← 【拡張済】CoarseGrainer に use_bias / init_bias
│   ├── training.py              ← 【拡張済】ε スケジュール Eq.(B9)・EMA・バイアス・critic 構造・device
│   ├── chipping.py              ← 【新規】チッピング・凝集模型の MC シミュレータ（ising.py に相当）
│   ├── experiment_chipping.py   ← 【新規】003 の STEP 1〜4（experiment.py に相当）
│   ├── plots_chipping.py        ← 【新規】Fig.12a/b 相当 + 補助図（plots.py に相当）
│   └── ising.py, rg.py, experiment.py, plots.py   ← 002 専用（変更しない）
└── tests/
    └── test_chipping.py         ← 物理・幾何の最小テスト（§9）
```

### 2.1 既存実装との関係（再利用方針）
* [model.py](rsmi/model.py) の `CoarseGrainer`（Gumbel-sigmoid による二値 h）と `SeparableCritic`（f(h,e)=u(h)·w(e)）、[training.py](rsmi/training.py) の `infonce_loss` / `train_rsmi` / `evaluate_infonce` は**系に依存しない**（入力は (サンプル数, n_v) と (サンプル数, n_e) のテンソルのみ）。
* 入口スクリプトと `rsmi/` は同じ `002_experiments/` にあるので `from rsmi.xxx import ...` でそのまま import できる。**コピーせず、元のモジュールに後方互換な引数を追加して拡張**する。
* 後方互換の約束：**追加引数はすべて既定値で 002 と同じ挙動・同じ乱数消費**にする（例：バイアスは乱数を使わずに 0 で初期化）。

| # | 拡張内容 | 場所 / 引数 | 状態 |
|---|----------|-------------|------|
| 1 | 粗視化にバイアス項（§6.2） | `CoarseGrainer(use_bias=False, init_bias=0.0)`, `train_rsmi(use_bias=..., init_bias=...)` | 済 |
| 2 | Gumbel 温度スケジュール Eq.(B9) `ε_t = max(ε_min, ε_max·exp(−r t))` | `train_rsmi(temperature_schedule="anneal"\|"paper", temperature_start=ε_max, temperature_end=ε_min, temperature_decay_rate=r)`、関数 `gumbel_temperature_paper` | 済 |
| 3 | I_NCE の指数移動平均（論文の「maximal RSMI = 移動平均」） | `TrainingHistory.i_nce_ema`（`ema_alpha`）、関数 `exponential_moving_average` | 済 |
| 4 | 入力前処理（§4.3）をモデルの外で行う | `dataset.transform_inputs(kind="linear"\|"log1p", scale)`, `dataset.FeatureStandardizer` | 済 |
| 5 | `device` 引数（cuda があれば使用、なければ CPU） | `train_rsmi(device=None)`（None なら V と同じ）、`evaluate_infonce` はモデルのデバイスに合わせる | 済 |
| 6 | critic 構造の切替（論文値 32 ユニット×2, 埋め込み 8） | `train_rsmi(critic_kwargs=dict(embed_dim, hidden_h, hidden_e))` | 済 |
| 7 | λ の初期化スケール（§4.3） | `train_rsmi(init_scale=0.5)` | 済 |
| 8 | 1D 窓の幾何と切り出し（§4） | `dataset.Geometry1D`, `dataset.extract_v_e_pairs_1d` | 未 |
| 9 | 出力 k 次元の粗視化（A3） | `CoarseGrainer(n_h=1)` | 未（A3 実施時） |

* **回帰確認（rsmi/ を変更するたびに必須）**：`002_experiments/` で
  `python 002_run_2d_ising_sampling.py --outdir /tmp/002_check` を実行し、図 6 枚が [002_out/](002_out/) と**ピクセル単位で一致**すること、ログ（I_NCE・λ・結合定数）が経過秒数以外一致することを確認する（002 は CPU・シード固定で決定論的。拡張 1〜7 の実装後に一致を確認済み）。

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
    init: str = "uniform",    # "uniform"(m_i=ρ) | "random"(多項分布)
) -> np.ndarray:              # (n_chains * n_samples_per_chain, L), int32
```

### 3.2 実装方針
* **チェーン方向にベクトル化**：R 本の独立チェーンを `m.shape == (R, L)` で持ち、1 試行ごとに R 本同時に `(サイト, 操作, 方向)` を乱数で決めて fancy indexing で更新。チェーン間で衝突しないので正しい。
  * 乱数は 1 スイープ分（L×R）をまとめて生成してからループ（Python オーバーヘッド削減）。
* **高速化オプション**：`numba` が import できれば `@njit` 版の内側ループ（チェーン×試行の二重ループ）を使う。requirements には「任意」として追記。
  * 参考コスト（numpy 版、事前検証の実測）：L=128, R=64, 1500 スイープ ≈ 11 秒。L=256 では 1 スイープ当たり約 2 倍。numba 版は 1〜2 桁高速を見込む。
* 初期状態は一様 m_i = ρ。凝縮相では凝縮体形成（粗大化）に時間がかかるので burn-in は w と L に応じて長めに取る（§3.3 で判定）。
* 生成配位は `003_out/cache/chipping_L{L}_w{w:.3f}_seed{seed}.npz` にキャッシュ（再実行時に再利用）。

### 3.3 定常性・相関時間のチェック（ログ出力）
* 観測量：`p(0)`, `⟨max_i m_i⟩/L`（凝縮体分率）, 2 点相関 C(r)=⟨m_i m_{i+r}⟩−ρ²
* burn-in の後半 2 区間で観測量が統計誤差内で一致すること、を自動チェックし警告を出す。
* `n_thin` は `max m` の自己相関時間 τ_int の 2 倍以上を推奨（ログに τ_int を表示）。

### 3.4 サンプル数
| プリセット | L | R | n_burn_in | 保存配位数 / w | w の点数 |
|---|---|---|---|---|---|
| QUICK | 64 | 64 | 500 | 1 000 | 5 |
| DEFAULT | 256 | 128 | 3 000 | 8 000 | 13 |
| PAPER | 256 | 256 | 10 000 | 20 000 | 16 |

w グリッド（DEFAULT）：`[0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.33, 0.36, 0.4, 0.5, 0.8, 1.0]`
（論文 Fig. 12b の点の配置にならい、w_c=1/3 近傍を密にする）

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
  * 論文は L_V を明示していないため 8 を既定とし、{4, 8, 16} を感度解析（§7, A2）。

### 4.2 切り出し
* 並進対称性を使い、1 配位から `n_windows` 個のランダムなオフセット s を選んで `np.roll(config, −s)` 相当のインデックスで V・E を取る（周期境界）。
* **反転対称性**（左右対称なダイナミクス）でデータ拡張可能（オプション、既定 off）。
* 同一配位由来の窓が同じミニバッチに入ると InfoNCE の負例が独立でなくなるため、**全体シャッフル**＋「1 配位あたり n_windows を小さめ（≤4）」にする。
* 学習 / テスト分割は**配位単位**で行う（窓単位で分けると同じ配位がリークする）。

### 4.3 入力前処理（整数・重い裾の質量への対応）
イジング（±1）と違い、質量は 0〜L の非負整数で、凝縮相では O(L) の外れ値が出る。

| 入力 | 既定の変換 | 理由 |
|------|------------|------|
| V → 粗視化 Λ·v | `v / ρ`（線形のまま） | 論文の結論「最適フィルタ = V 内質量の平均」を Λ の形としてそのまま解釈するため |
| E → critic | `log1p(m)` を特徴ごとに標準化（学習データの平均・標準偏差） | 凝縮体の巨大値で MLP が飽和・発散するのを防ぐ |

* 変換は `rsmi.dataset.transform_inputs` / `FeatureStandardizer`（標準化の統計量は学習データのみから求める）で行い、`--v-transform {linear,log1p}` / `--e-transform {linear,log1p}` で切替可能にし、アブレーション（A4）で結果の頑健性を確認。
* 粗視化側を linear にしても sigmoid が飽和するだけで数値的には安全。初期化スケールは `train_rsmi(init_scale=0.5 / sqrt(L_V))` 程度に下げる。

---

## 5. STEP 3：RSMI-NE 本体（`rsmi/model.py`, `rsmi/training.py` を拡張して利用）

### 5.1 ネットワーク
```
v ∈ R^{L_V} ──[Λ: 線形 1 層 + バイアス, 出力 1]──> logit ──[Gumbel-sigmoid(ε)]──> h ∈ (−1,1)  (評価時は h=±1)
e ∈ R^{n_e} ──[MLP_e: n_e→128→128→16, ReLU]──┐
h ──────────[MLP_h: 1→32→32→16, ReLU]────────┴─> F_ij = u(h_i)·w(e_j)   (K×K 点数行列)
I_NCE = log K − CrossEntropy(F, diag)
```
* **H は 1 成分の二値**（|H|=1）。根拠：Fig. 12b の最大値 ≈0.58 nats < log 2 = 0.693 nats で、1 ビットに収まる。|H|=2 は感度解析（A3）で確認。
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
2. **保守的方式**：学習済み Λ を固定し、ハード h=±1 で **critic を新規に学習**→テストデータで I_NCE を評価（002 の STEP 3 と同じ `evaluate_infonce`）。平均 ± 標準誤差。

Fig. 12b には (2) の「n_seeds 中の最大値」を主系列、(1) を薄い補助線で示す。

---

## 6. STEP 4：実験プロトコル（`rsmi/experiment_chipping.py`）

```
for w in w_grid:
    configs = step1_simulate(w)                       # キャッシュあり
    stats[w] = 観測量（p(m), max m/L, C(r)）
    V, E   = step2_extract(configs, geom)              # 配位単位で train/test 分割
    for seed in range(n_seeds):
        Λ, hist = step3_train(V_tr, E_tr, seed)
        I_soft  = EMA(hist)
        I_hard  = evaluate_fixed_filter(Λ, V_tr, E_tr, V_te, E_te)
    record(w, best seed の I, Λ, 全シードの分布)
save CSV: 003_out/rsmi_vs_w.csv  (w, I_soft_max, I_hard_max, I_hard_mean, I_hard_sem, uniformity(Λ), ...)
```

### 6.1 フィルタの一様性の定量化（G3）
`uniformity(Λ) = |Σ_i Λ_i| / (Σ_i |Λ_i|)` ∈ [0,1]（1 = 全成分同符号）と、変動係数 `std(Λ)/|mean(Λ)|` を記録。

### 6.2 バイアス項と対照フィルタ（002 の STEP 3 に相当）
* 質量は非負なので、バイアス無しの Λ·v では logit が常に一方に偏り、「V の質量が多いか少ないか」という二値化の境界を表現できない。
  → 粗視化は **`CoarseGrainer(use_bias=True)`**（logit = Λ·v + b）とし（002 は既定の `use_bias=False` のまま）、h = sign(Λ·v − c) の閾値 c = −b も学習する。
* 各 w で以下の固定フィルタの I(H:E) を同じ手順で評価し、学習フィルタが最良かを確認:
  * 一様平均（mass averaging、閾値は学習データの Σv の中央値）、単一サイト（decimation）、交互符号、ランダム

---

## 7. 感度解析・アブレーション（論文の記述を検証するための追加実験）

| ID | 内容 | 期待・目的 |
|----|------|-----------|
| A1 | L_B ∈ {2, 4, 8, 16} | 低 w 相の値が L_B にほぼ依存しない（保存則由来, §8）か、転移付近のピークが L_B とともに鋭くなるか |
| A2 | L_V ∈ {4, 8, 16} | 論文で未記載のパラメータへの依存性を把握 |
| A3 | \|H\| ∈ {1, 2}（2 成分版は `rsmi/model.py` の `CoarseGrainer` に出力次元 `n_h`（既定 1）を追加して拡張） | 2 成分にしても I が有意に増えなければ \|H\|=1 が十分 |
| A4 | 入力前処理 linear / log1p | 結論が前処理に依存しないこと |
| A5 | **E = 残り全部 vs. 有限幅シェル（env_width=16）** | §8 の保存則寄与の切り分け |
| A6 | L ∈ {128, 256, 512} | 有限サイズ効果、ピーク位置 w*(L) → 1/3 への収束 |

---

## 8. 物理的注意点（結果解釈のための設計上の論点）

1. **質量保存による RSMI の下駄**
   w=0 では定常状態が積測度（§1.2 で幾何分布を確認）なので、*局所的な*空間相関は存在しない。それでも論文 Fig. 12b は w=0 で約 0.14 nats を示す。これは有限系の**総質量保存**（Σ_V + Σ_B + Σ_E = L）により、E を「系の残り全部」とすると Σ_E から Σ_V が部分的に分かるためと解釈できる。
   → 既定の E = 残り全部で論文値を再現し、A5 の有限シェル版では w=0 で I ≈ 0 となることを確認して寄与を分離する。
2. **凝縮相の値**：凝縮体（m≈L(1−ρ_c/ρ)）が V にあるか否かは、E 側の「凝縮体の不在」から分かるので、h=「V の質量が大きいか」で 1 ビット近い情報が取れる。ただし凝縮体が V に入る確率は L_V/L と小さく h の分布が偏るため、エントロピー H(h) が log 2 を下回り、~0.46 nats 程度で飽和すると予想。
3. **非平衡性**：アルゴリズムはハミルトニアンを使わないので変更不要。ただし定常状態への緩和（凝縮相の粗大化）が不十分だと結果が w ではなく緩和時間に依存するため、§3.3 のチェックを必須とする。

---

## 9. テスト（`002_experiments/tests/test_chipping.py`, pytest）

最小限、物理と幾何の正しさだけを確認する:
1. **質量保存**：任意の w で全スイープ後 Σ m_i = ρL
2. **w=0 の定常分布**：p(0) ≈ 1/2, p(1) ≈ 1/4（許容誤差 0.02、L=64, 小規模）
3. **窓の切り出し**：V・B・E が互いに素で、和集合が全サイト（env_width=None の場合）、周期境界を跨いでも正しい
4. **InfoNCE の健全性**：E を V と独立にシャッフルしたデータで I_NCE ≈ 0（|I| < 0.02）

---

## 10. 出力物（`003_out/`）

| ファイル | 内容 |
|----------|------|
| `fig12a_mass_distribution.png` | p(m) の log-log 図（w = 0.02, 0.33, 5.0）。論文 Fig. 12a 相当 |
| `fig12b_rsmi_vs_w.png` | 最大 RSMI vs w（誤差棒・w_c=1/3 の縦線）。論文 Fig. 12b 相当 |
| `fig_filters.png` | 各 w の学習済み Λ（棒グラフ）と uniformity |
| `fig_training.png` | 代表的な w（0.1, 1/3, 1.0）の I_NCE 学習曲線（生値 + EMA）と ε スケジュール |
| `fig_ablation_*.png` | A1–A6 の結果 |
| `fig_observables.png` | ⟨max m⟩/L, p(0), C(r) の w 依存（物理側の参照） |
| `rsmi_vs_w.csv` | 数値結果一式 |

---

## 11. CLI と実行時間の目安

```bash
cd 002_experiments
python 003_run_chipping_aggregation.py --quick            # 動作確認（数分）
python 003_run_chipping_aggregation.py                    # DEFAULT（CPU で 1〜2 時間程度を想定）
python 003_run_chipping_aggregation.py --preset paper     # 論文規模（numba 推奨、数時間）
python 003_run_chipping_aggregation.py --ablation A1,A5   # アブレーション指定
# 共通: --seed, --outdir（既定 003_out）, --device {cpu,cuda}, --w-grid 0,0.1,0.33,1 --n-seeds 5 --no-cache
```

時間配分の見積り（DEFAULT, CPU）：サンプリング 1 w あたり数分（numba で 1 分未満）、学習 1 シードあたり 1〜2 分（K=400, n_e=232, 数千ステップ）× 5 シード × 13 点。

---

## 12. 実装順序（マイルストーン）

0. **（済）** `rsmi/model.py` / `rsmi/training.py` / `rsmi/dataset.py` を後方互換で拡張（§2.1 の 1〜7）→ 002 を再実行し `002_out/` と一致することを確認
1. `rsmi/chipping.py` + テスト 1, 2 → `fig12a` と `fig_observables` を出し、w_c≈1/3 の物理を確認
2. `rsmi/dataset.py` に Geometry1D を追加 + テスト 3
3. 拡張済みの `train_rsmi` でテスト 4（InfoNCE の健全性）
4. `rsmi/experiment_chipping.py` で単一 w の学習 → 対照フィルタ比較
5. w スキャンで `fig12b` → G2, G3 を判定
6. アブレーション A1–A6

※ `rsmi/` の共有モジュール（model / training / dataset / config）を変更したら、その都度 §2.1 の回帰確認（002 の再実行と `002_out/` との比較）を行う。

---

## 13. 未確定事項（論文に明記がなく、本設計で仮決めしたもの）

| 項目 | 仮決め | 根拠 |
|------|--------|------|
| L_V | 8 | 未記載。A2 で感度確認 |
| E の範囲 | 系の残り全部 | Sec. II.A の定義「E forms the remainder of the system」と w=0 の非ゼロ値 |
| H の成分数・種類 | 1 成分の二値 | Fig. 12b の値 < log 2 |
| 粗視化のバイアス | あり | 非負の質量を二値化するための閾値が必要 |
| 入力前処理 | V: 線形, E: log1p + 標準化 | 数値安定性 |
| 移動方向 | 左右どちらか一方を等確率 | 質量保存 |
| サンプル数・学習ステップ | §3.4, §5.2 | Table II（dimer）からの類推 |
