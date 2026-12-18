#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RSMI-NE チュートリアル：2次元イジング模型で「最適な粗視化フィルタ」を学習する
==========================================================================

解説記事の 4 つの「難しさ → 近似」にそのまま対応させて実装しています。

  難しさ① 分布が計算できない        → クラスター更新モンテカルロで P(v,b,e) からサンプル
  難しさ② サンプルから I が測れない  → InfoNCE 下界（N 択クイズ = N クラス分類）
  難しさ③ h が離散で微分できない     → Gumbel-softmax（2 値なので Gumbel-sigmoid）
  難しさ④ 下界ならではの限界         → log N の天井・他フィルタとの比較で確認

後半（解析パート）では、学習したフィルタ λ を「くりこみ変換」として繰り返し適用し、
  (A) T<Tc / T=Tc / T>Tc で粗視化配位がどう流れるか（スナップショット）
  (B) 最近接相関・磁化の RG フロー（固定点への流れ）
  (C) T=Tc での相関関数の自己相似性（G(r) ∝ r^{-1/4} の重ね合わせ）
を可視化し、系のマクロなふるまい（相転移・臨界現象）を実感します。

必要なもの: numpy, scipy, matplotlib, torch
実行例:
    python rsmi_ne_ising.py            # 標準設定（CPU で数分程度）
    python rsmi_ne_ising.py --quick    # 動作確認用の軽量設定
    python rsmi_ne_ising.py --show     # 図を画面にも表示
図は ./rsmi_out/ に PNG で保存されます。
"""

import argparse
import math
import os
import time

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

import torch
import torch.nn as nn
import torch.nn.functional as F

import matplotlib
import matplotlib.pyplot as plt

# 2 次元イジング模型（J=1, k_B=1）の厳密な臨界点
BETA_C = 0.5 * math.log(1.0 + math.sqrt(2.0))   # ≈ 0.4407
T_C = 1.0 / BETA_C                               # ≈ 2.269


# =============================================================================
# 難しさ①：分布そのものが計算できない → モンテカルロサンプリング
# =============================================================================
class IsingClusterMC:
    """
    周期境界の L×L イジング模型を Swendsen–Wang クラスター更新でサンプリングする。

    Wolff 法と同じく Fortuin–Kasteleyn 表現にもとづくクラスター更新で、
    重みの比 e^{-βΔH} しか使わない（＝分配関数 Z を知らなくてよい）。
    臨界点付近でも臨界減速が小さく、numpy/scipy だけで高速に書けるので採用した。
      1. 同じ向きの隣接スピン間に確率 p = 1 - e^{-2β} でボンドを張る
      2. ボンドでつながったクラスターを求める
      3. 各クラスターを確率 1/2 で反転する
    """

    def __init__(self, L, beta, rng, init="random"):
        self.L, self.beta, self.rng = L, beta, rng
        if init == "random":
            self.s = rng.choice(np.array([-1, 1], dtype=np.int8), size=(L, L))
        else:
            self.s = np.ones((L, L), dtype=np.int8)
        idx = np.arange(L * L).reshape(L, L)
        self.idx = idx.ravel()
        self.nbrs = (np.roll(idx, -1, axis=1).ravel(),   # 右隣
                     np.roll(idx, -1, axis=0).ravel())   # 下隣
        self.p_bond = 1.0 - math.exp(-2.0 * beta)

    def sweep(self):
        s = self.s.ravel()
        n = s.size
        rows, cols = [], []
        for nb in self.nbrs:
            active = (s == s[nb]) & (self.rng.random(n) < self.p_bond)
            rows.append(self.idx[active])
            cols.append(nb[active])
        rows = np.concatenate(rows)
        cols = np.concatenate(cols)
        graph = coo_matrix((np.ones(rows.size, dtype=np.int8), (rows, cols)), shape=(n, n))
        n_clusters, labels = connected_components(graph, directed=False)
        flip = self.rng.random(n_clusters) < 0.5
        self.s = np.where(flip[labels], -s, s).astype(np.int8).reshape(self.L, self.L)


def generate_configs(L, beta, n_configs, n_burn, n_thin, rng, verbose=True):
    """熱平衡化（burn-in）後、n_thin スイープごとに 1 枚ずつ配位を保存する。"""
    mc = IsingClusterMC(L, beta, rng)
    for _ in range(n_burn):                      # burn-in: 初期状態の記憶を消す
        mc.sweep()
    out = np.empty((n_configs, L, L), dtype=np.int8)
    t0 = time.time()
    for k in range(n_configs):
        for _ in range(n_thin):                  # 間引き: サンプル間の相関を減らす
            mc.sweep()
        out[k] = mc.s
        if verbose and (k + 1) % max(1, n_configs // 5) == 0:
            print(f"    MC: {k + 1:5d}/{n_configs} configs  ({time.time() - t0:.1f}s)")
    return out


class Geometry:
    """
    窓（W×W）の中に 注目ブロック V・バッファ B・環境 E を配置する。

        ┌──────────── E（幅 le の殻）────────────┐
        │   ┌──── B（幅 lb の殻）────┐            │
        │   │      ┌── V ──┐        │            │
        │   │      │ lv×lv │        │            │
        │   │      └───────┘        │            │
        │   └───────────────────────┘            │
        └────────────────────────────────────────┘
    """

    def __init__(self, lv=2, lb=2, le=4):
        self.lv, self.lb, self.le = lv, lb, le
        self.W = lv + 2 * lb + 2 * le
        c0 = lb + le
        self.v_slice = (slice(c0, c0 + lv), slice(c0, c0 + lv))
        inner = np.zeros((self.W, self.W), dtype=bool)
        inner[le:le + lv + 2 * lb, le:le + lv + 2 * lb] = True   # V ∪ B
        self.e_mask = ~inner
        self.n_v = lv * lv
        self.n_e = int(self.e_mask.sum())


def extract_pairs(configs, geom, n_windows, rng):
    """
    各配位から (v, e) を切り出す。B は捨てる ＝ B についての周辺化。
    並進対称性を使って 1 枚の配位から n_windows 個の窓をランダムな位置で取る。
    """
    n_conf, L, _ = configs.shape
    ar = np.arange(geom.W)
    V_list, E_list = [], []
    for c in range(n_conf):
        y0 = rng.integers(0, L, size=n_windows)
        x0 = rng.integers(0, L, size=n_windows)
        rows = (y0[:, None, None] + ar[None, :, None]) % L
        cols = (x0[:, None, None] + ar[None, None, :]) % L
        win = configs[c][rows, cols]                         # (n_windows, W, W)
        V_list.append(win[:, geom.v_slice[0], geom.v_slice[1]].reshape(n_windows, -1))
        E_list.append(win[:, geom.e_mask])
    V = np.concatenate(V_list).astype(np.float32)
    E = np.concatenate(E_list).astype(np.float32)
    perm = rng.permutation(len(V))   # 同じ配位の窓が同じミニバッチに偏らないようシャッフル
    return V[perm], E[perm]


# =============================================================================
# 難しさ③：h が離散 → Gumbel-sigmoid による連続緩和（粗視化写像 Λ）
# =============================================================================
class CoarseGrainer(nn.Module):
    """
    Λ: V 上の線形フィルタ λ。ロジット λ·v から 1 ビットの粗視化スピン h=±1 を作る。
      P_Λ(h=+1 | v) = sigmoid(λ·v)
    学習時は Gumbel-sigmoid（Binary Concrete）で微分可能に緩和する。
    """

    def __init__(self, n_v, init_lambda=None, init_scale=0.5):
        super().__init__()
        if init_lambda is None:
            init = init_scale * torch.randn(n_v)
        else:
            init = torch.as_tensor(init_lambda, dtype=torch.float32).clone()
        self.lam = nn.Parameter(init)

    def logits(self, v):
        return v @ self.lam                                   # (B,)

    def relaxed(self, v, tau):
        """学習用：連続緩和した h ∈ (-1, 1)。τ→0 で ±1 に近づく。"""
        u = torch.rand(v.shape[0], device=v.device).clamp(1e-6, 1 - 1e-6)
        logistic_noise = torch.log(u) - torch.log1p(-u)       # = Gumbel₁ - Gumbel₂
        y = torch.sigmoid((self.logits(v) + logistic_noise) / tau)
        return (2.0 * y - 1.0).unsqueeze(1)                   # (B, 1)

    @torch.no_grad()
    def sample_hard(self, v):
        """評価用：確率的粗視化 P_Λ(h|v) から離散的な h=±1 をサンプル。"""
        p = torch.sigmoid(self.logits(v))
        return (2.0 * (torch.rand_like(p) < p).float() - 1.0).unsqueeze(1)


# =============================================================================
# 難しさ②：I が直接測れない → InfoNCE（N 択クイズ）
# =============================================================================
def mlp(n_in, n_hidden, n_out, depth=2):
    layers, d = [], n_in
    for _ in range(depth):
        layers += [nn.Linear(d, n_hidden), nn.ReLU()]
        d = n_hidden
    layers.append(nn.Linear(d, n_out))
    return nn.Sequential(*layers)


class SeparableCritic(nn.Module):
    """分離型 critic f(h,e) = u(h)ᵀ w(e)。点数行列は S = U Wᵀ の行列積 1 回で計算できる。"""

    def __init__(self, n_h, n_e, d_embed=16, hidden_h=32, hidden_e=128):
        super().__init__()
        self.u = mlp(n_h, hidden_h, d_embed)
        self.w = mlp(n_e, hidden_e, d_embed)

    def forward(self, h, e):
        return self.u(h) @ self.w(e).T                        # S_ij = f(h_i, e_j)


def infonce_loss(S):
    """
    第 i 行 = 「h_i の本物の相手は e_1..e_N のどれか？」という N 択問題。
    正解は対角（ラベル i）なので、N クラス分類の交差エントロピーがそのまま
        L = -I_NCE + log N
    になる。
    """
    labels = torch.arange(S.shape[0], device=S.device)
    loss = F.cross_entropy(S, labels)
    i_nce = math.log(S.shape[0]) - loss
    return loss, i_nce


class BatchIterator:
    """エポックごとにシャッフルし、重複のないミニバッチを返す（重複があると正解が 2 つになる）。"""

    def __init__(self, n, batch, gen):
        self.n, self.batch, self.gen = n, batch, gen
        self._new_epoch()

    def _new_epoch(self):
        self.perm = torch.randperm(self.n, generator=self.gen)
        self.pos = 0

    def next(self):
        if self.pos + self.batch > self.n:
            self._new_epoch()
        idx = self.perm[self.pos:self.pos + self.batch]
        self.pos += self.batch
        return idx


def train_rsmi(V, E, n_steps, batch, learn_filter=True, init_lambda=None,
               lr_critic=1e-3, lr_filter=1e-2, tau_start=1.0, tau_end=0.1,
               seed=0, log_every=500, label=""):
    """
    max_{Λ,θ} I_NCE(Λ, θ) を Adam で同時に最適化する（learn_filter=False なら θ だけ）。
      θ（critic）の更新 → 下界が真の I に近づく（I の推定）
      Λ（フィルタ）の更新 → I そのものが大きくなる（粗視化の改善）
    """
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    cg = CoarseGrainer(V.shape[1], init_lambda)
    cg.lam.requires_grad_(learn_filter)
    critic = SeparableCritic(1, E.shape[1])

    groups = [{"params": critic.parameters(), "lr": lr_critic}]
    if learn_filter:
        groups.append({"params": [cg.lam], "lr": lr_filter})
    opt = torch.optim.Adam(groups)

    it = BatchIterator(len(V), batch, gen)
    hist_i, hist_tau, hist_lam = [], [], []
    t0 = time.time()
    for step in range(n_steps):
        idx = it.next()
        v, e = V[idx], E[idx]
        if learn_filter:
            # τ を指数的に下げて、徐々に離散的な粗視化へ近づける
            tau = tau_start * (tau_end / tau_start) ** (step / max(1, n_steps - 1))
            h = cg.relaxed(v, tau)
        else:
            tau = float("nan")
            h = cg.sample_hard(v)
        S = critic(h, e)
        loss, i_nce = infonce_loss(S)
        opt.zero_grad()
        loss.backward()
        opt.step()

        hist_i.append(i_nce.item())
        hist_tau.append(tau)
        hist_lam.append(cg.lam.detach().clone().numpy())
        if log_every and (step + 1) % log_every == 0:
            recent = np.mean(hist_i[-log_every:])
            lam_str = np.array2string(cg.lam.detach().numpy(), precision=2, suppress_small=True)
            print(f"    {label}step {step + 1:5d}  I_NCE≈{recent:.4f} nats  "
                  f"tau={tau:.3f}  lambda={lam_str}  ({time.time() - t0:.0f}s)")
    return cg, critic, dict(I=np.array(hist_i), tau=np.array(hist_tau), lam=np.array(hist_lam))


@torch.no_grad()
def evaluate_infonce(cg, critic, V, E, batch, n_repeat=5, seed=123):
    """テストデータ上で（離散 h を使って）I_NCE を評価する。"""
    gen = torch.Generator().manual_seed(seed)
    vals = []
    for _ in range(n_repeat):
        perm = torch.randperm(len(V), generator=gen)
        for k in range(len(V) // batch):
            idx = perm[k * batch:(k + 1) * batch]
            h = cg.sample_hard(V[idx])
            _, i_nce = infonce_loss(critic(h, E[idx]))
            vals.append(i_nce.item())
    return float(np.mean(vals)), float(np.std(vals) / math.sqrt(len(vals)))


# =============================================================================
# 解析パート：学習したフィルタを「くりこみ変換」として使う
# =============================================================================
def apply_filter(configs, lam, lv, rng):
    """
    配位全体を lv×lv ブロックに分け、各ブロックに同じフィルタを適用して 1 スピンにする
    （決定論的版：h = sign(λ·v)、同点はランダム）。L → L/lv。
    """
    n, L, _ = configs.shape
    Lk = L // lv
    blocks = configs[:, :Lk * lv, :Lk * lv].reshape(n, Lk, lv, Lk, lv)
    blocks = blocks.transpose(0, 1, 3, 2, 4).reshape(n, Lk, Lk, lv * lv).astype(np.float32)
    logit = blocks @ lam.astype(np.float32)
    tie = rng.choice(np.array([-1, 1], dtype=np.int8), size=logit.shape)
    h = np.where(logit > 1e-6, 1, np.where(logit < -1e-6, -1, tie))
    return h.astype(np.int8)


def rg_flow(configs, lam, lv, n_steps, rng):
    levels = [configs]
    for _ in range(n_steps):
        levels.append(apply_filter(levels[-1], lam, lv, rng))
    return levels


def nn_correlation(conf):
    """最近接相関 ⟨s_i s_{i+1}⟩（実効的な結合の強さの目安）。"""
    c = conf.astype(np.float32)
    return 0.5 * (np.mean(c * np.roll(c, 1, axis=1)) + np.mean(c * np.roll(c, 1, axis=2)))


def abs_magnetization(conf):
    return float(np.mean(np.abs(conf.astype(np.float32).mean(axis=(1, 2)))))


def correlation_function(conf):
    """G(r) = ⟨s(0) s(r)⟩ を FFT で計算（x, y 方向の平均）。r = 0..L/2-1"""
    n, L, _ = conf.shape
    f = np.fft.fft2(conf.astype(np.float64))
    c = np.fft.ifft2(np.abs(f) ** 2).real.mean(axis=0) / (L * L)
    return 0.5 * (c[0, :L // 2] + c[:L // 2, 0])


# =============================================================================
# メイン
# =============================================================================
def main():
    ap = argparse.ArgumentParser(description="RSMI-NE tutorial on the 2D Ising model")
    ap.add_argument("--quick", action="store_true", help="軽量設定で動作確認")
    ap.add_argument("--show", action="store_true", help="図を画面に表示する")
    ap.add_argument("--outdir", default="rsmi_out")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if args.quick:
        P = dict(L=32, n_configs=600, n_burn=100, n_thin=2, n_windows=8,
                 steps=1500, steps_eval=600, batch=128,
                 L_rg=64, n_conf_rg=60, n_rg=3)
    else:
        P = dict(L=64, n_configs=3000, n_burn=300, n_thin=2, n_windows=8,
                 steps=5000, steps_eval=2000, batch=256,
                 L_rg=128, n_conf_rg=200, n_rg=4)

    os.makedirs(args.outdir, exist_ok=True)
    if not args.show:
        plt.switch_backend("Agg")
    rng = np.random.default_rng(args.seed)
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    geom = Geometry(lv=2, lb=2, le=4)

    print("=" * 72)
    print("RSMI-NE tutorial: 2D Ising model at T = Tc = %.4f" % T_C)
    print(f"  window {geom.W}x{geom.W}: |V|={geom.n_v}, buffer width={geom.lb}, "
          f"|E|={geom.n_e} spins (shell width {geom.le})")
    print("=" * 72)

    # ---------------------------------------------------------------- 難しさ①
    print("\n[1] Monte Carlo sampling (Swendsen-Wang cluster update) at T = Tc")
    configs = generate_configs(P["L"], BETA_C, P["n_configs"], P["n_burn"], P["n_thin"], rng)
    print(f"    <|m|> = {abs_magnetization(configs):.3f},  "
          f"<s_i s_i+1> = {nn_correlation(configs):.3f}  (exact infinite-L NN corr at Tc: 0.7071)")

    V, E = extract_pairs(configs, geom, P["n_windows"], rng)
    n_test = len(V) // 5
    V_te, E_te = torch.from_numpy(V[:n_test]), torch.from_numpy(E[:n_test])
    V_tr, E_tr = torch.from_numpy(V[n_test:]), torch.from_numpy(E[n_test:])
    print(f"    (v,e) pairs: train {len(V_tr)}, test {len(V_te)}  "
          f"(B is simply discarded = marginalization over B)")

    # ------------------------------------------------------- 難しさ② + ③
    print("\n[2+3] Joint training of filter Lambda and critic theta by maximizing InfoNCE")
    print(f"      batch N = {P['batch']}  ->  ceiling log N = {math.log(P['batch']):.3f} nats")
    cg, critic, hist = train_rsmi(V_tr, E_tr, P["steps"], P["batch"], learn_filter=True,
                                  seed=args.seed, log_every=max(1, P["steps"] // 10))
    lam = cg.lam.detach().numpy().copy()
    lam_disp = lam * np.sign(lam.sum() if lam.sum() != 0 else 1.0)   # h→-h の対称性で符号をそろえる
    print(f"    learned lambda = {np.round(lam_disp, 3)}")
    print(f"    normalized     = {np.round(lam_disp / np.abs(lam_disp).max(), 3)}"
          "   (all ~1 => majority-rule block spin)")

    # ---------------------------------------------------------------- 難しさ④
    print("\n[4] Compare I(H:E) lower bounds of various filters (fresh critic, discrete h)")
    s = 8.0   # 大きなスケール ⇒ ほぼ決定論的な粗視化
    lv = geom.lv
    filters = {
        "learned (RSMI)": lam,
        "majority rule": s * np.ones(lv * lv),
        "decimation": s * np.eye(lv * lv)[0],
        "checkerboard": s * np.array([(-1) ** (i // lv + i % lv) for i in range(lv * lv)], float),
    }
    rr = np.random.default_rng(args.seed + 7)
    for k in range(2):
        r = rr.normal(size=lv * lv)
        filters[f"random #{k + 1}"] = s * r / np.abs(r).max()

    results = {}
    for name, f in filters.items():
        c_f, crit_f, _ = train_rsmi(V_tr, E_tr, P["steps_eval"], P["batch"], learn_filter=False,
                                    init_lambda=f, seed=args.seed + 1, log_every=0)
        mean, err = evaluate_infonce(c_f, crit_f, V_te, E_te, P["batch"])
        results[name] = (mean, err)
        print(f"    {name:16s} lambda={np.round(f / np.abs(f).max(), 2)}  "
              f"I_NCE = {mean:.4f} ± {err:.4f} nats   ({mean / math.log(2):.3f} bits)")
    print(f"    note: I(H:E) <= H(H) <= log 2 = {math.log(2):.3f} nats  << log N, so the ceiling is harmless")

    # ============================================================ 図 1〜3
    print("\n[Figures] training / filter / comparison")
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
    w = max(1, P["steps"] // 50)
    smooth = np.convolve(hist["I"], np.ones(w) / w, mode="valid")
    ax[0].plot(hist["I"], alpha=0.25, lw=0.5, color="C0")
    ax[0].plot(np.arange(len(smooth)) + w // 2, smooth, color="C0", label="I_NCE (moving avg)")
    ax[0].axhline(math.log(2), ls="--", color="gray", label="H(H) max = log 2")
    ax[0].set_xlabel("step"); ax[0].set_ylabel("nats"); ax[0].set_title("InfoNCE during training")
    ax0b = ax[0].twinx()
    ax0b.plot(hist["tau"], color="C3", lw=1); ax0b.set_ylabel("Gumbel temperature tau", color="C3")
    ax[0].legend(loc="center right", fontsize=8)

    sign = np.sign(hist["lam"].sum(axis=1, keepdims=True)); sign[sign == 0] = 1
    for i in range(lv * lv):
        ax[1].plot((hist["lam"] * sign)[:, i], label=f"lambda[{i}]")
    ax[1].set_xlabel("step"); ax[1].set_title("Filter components during training")
    ax[1].legend(fontsize=8)

    vmax = np.abs(lam_disp).max()
    im = ax[2].imshow(lam_disp.reshape(lv, lv), cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    for (yy, xx), val in np.ndenumerate(lam_disp.reshape(lv, lv)):
        ax[2].text(xx, yy, f"{val:.2f}", ha="center", va="center", fontsize=12)
    ax[2].set_title("Learned optimal filter lambda on V")
    ax[2].set_xticks([]); ax[2].set_yticks([])
    plt.colorbar(im, ax=ax[2], fraction=0.046)
    fig.tight_layout(); fig.savefig(os.path.join(args.outdir, "fig1_training_filter.png"), dpi=130)

    fig, ax = plt.subplots(figsize=(8, 4))
    names = list(results)
    means = [results[n][0] for n in names]; errs = [results[n][1] for n in names]
    colors = ["C3" if n.startswith("learned") else "C0" for n in names]
    ax.bar(names, means, yerr=errs, color=colors, capsize=4)
    ax.axhline(math.log(2), ls="--", color="gray", label="log 2 (1 bit)")
    ax.set_ylabel("I_NCE(H:E) [nats]"); ax.set_title("How much long-range info does each filter keep?")
    ax.legend(); plt.setp(ax.get_xticklabels(), rotation=20)
    fig.tight_layout(); fig.savefig(os.path.join(args.outdir, "fig2_filter_comparison.png"), dpi=130)

    # ============================================================ 解析パート
    print("\n[Analysis] Use the learned filter as an RG transformation")
    T_ratios = [0.90, 0.95, 1.00, 1.05, 1.10]
    flows = {}
    for tr in T_ratios:
        print(f"  T/Tc = {tr:.2f}")
        conf = generate_configs(P["L_rg"], BETA_C / tr, P["n_conf_rg"], P["n_burn"], 2, rng,
                                verbose=False)
        flows[tr] = rg_flow(conf, lam, lv, P["n_rg"], rng)

    # (A) スナップショット
    n_lv = P["n_rg"] + 1
    fig, ax = plt.subplots(len(T_ratios), n_lv, figsize=(2.3 * n_lv, 2.3 * len(T_ratios)))
    for r, tr in enumerate(T_ratios):
        for k in range(n_lv):
            a = ax[r, k]
            a.imshow(flows[tr][k][-1], cmap="gray", vmin=-1, vmax=1, interpolation="nearest")
            a.set_xticks([]); a.set_yticks([])
            if r == 0:
                a.set_title(f"RG step {k}\n({flows[tr][k].shape[1]}x{flows[tr][k].shape[1]})", fontsize=9)
            if k == 0:
                a.set_ylabel(f"T/Tc={tr:.2f}", fontsize=10)
    fig.suptitle("Repeated coarse-graining with the learned filter: ordered / critical / disordered")
    fig.tight_layout(); fig.savefig(os.path.join(args.outdir, "fig3_rg_snapshots.png"), dpi=130)

    # (B) RG フロー
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    cmap = plt.get_cmap("coolwarm")
    print("  NN correlation along the RG flow:")
    for j, tr in enumerate(T_ratios):
        nn_c = [nn_correlation(c) for c in flows[tr]]
        mags = [abs_magnetization(c) for c in flows[tr]]
        col = cmap(j / (len(T_ratios) - 1))
        ax[0].plot(range(n_lv), nn_c, "o-", color=col, label=f"T/Tc={tr:.2f}")
        ax[1].plot(range(n_lv), mags, "o-", color=col, label=f"T/Tc={tr:.2f}")
        print(f"    T/Tc={tr:.2f}: " + "  ".join(f"{x:.3f}" for x in nn_c))
    ax[0].set_xlabel("RG step"); ax[0].set_ylabel("<s_i s_i+1>")
    ax[0].set_title("Flow of effective coupling (NN correlation)")
    ax[0].set_ylim(-0.05, 1.05); ax[0].legend(fontsize=8)
    ax[1].set_xlabel("RG step"); ax[1].set_ylabel("<|m|>")
    ax[1].set_title("Flow of |magnetization| of coarse-grained spins")
    ax[1].set_ylim(-0.05, 1.05); ax[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(args.outdir, "fig4_rg_flow.png"), dpi=130)

    # (C) 臨界点での自己相似性
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for k, conf in enumerate(flows[1.00]):
        G = correlation_function(conf)
        Lk = conf.shape[1]
        r = np.arange(1, max(2, Lk // 4))
        if len(r) < 2:
            continue
        ax.loglog(r * lv ** k, G[r], "o-", ms=3, label=f"RG step {k} (L={Lk})")
    rr_ = np.array([lv, P["L_rg"] / 4])
    ax.loglog(rr_, 0.9 * (rr_ / lv) ** (-0.25), "k--", label="slope -eta = -1/4 (exact)")
    ax.set_xlabel("physical distance r (original lattice units)")
    ax.set_ylabel("G(r) = <s(0)s(r)>")
    ax.set_title("Self-similarity at T = Tc")
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(args.outdir, "fig5_critical_correlation.png"), dpi=130)

    print(f"\nDone. Figures saved in ./{args.outdir}/")
    print("""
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
""")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
