"""
RSMI トイ実装: 1次元イジング鎖（厳密計算版）
  鎖の構成:  [E_L | B_L | V(2スピン) | B_R | E_R]
  - V : 粗視化したいブロック（2スピン）
  - B : バッファ（V の直近。ここは "見ない" ことで短距離ゆらぎを除外）
  - E : 環境（遠方）
  粗視化写像  P_Λ(h|v) = sigmoid(2 h Λ·v),  h = ±1
  目的: I_Λ(H : E) を Λ について最大化
全状態を列挙するので MI は厳密（サンプリング誤差なし）。
"""
import itertools
import numpy as np
from scipy.optimize import minimize

def joint_V_E(K, n_buf, n_env, b=2):
    """P(v, e) を厳密に計算（バッファは周辺化）
    鎖の全スピン配位 2^N 通りを総当たりで列挙し、
    ボルツマン重み exp(K Σ s_i s_{i+1}) を (v, e) ごとに集計して
    同時分布 P(v, e) を厳密に作る。
    バッファ B のスピンは集計のキーに含めないため、自動的に和がとられる（周辺化）。
    K：無次元結合定数 K=J/(k_B T)
    n_buf：片側のバッファのスピン数
    n_env：片側の環境のスピン数
    b：ブロック V のスピン数
    """
    N = 2 * n_env + 2 * n_buf + b # 鎖の全スピン数
    iV = list(range(n_env + n_buf, n_env + n_buf + b)) # V のスピンのインデックス    
    iE = list(range(n_env)) + list(range(N - n_env, N)) # E のスピンのインデックス(両側の環境のインデックスを結合)
    V_states = list(itertools.product([-1, 1], repeat=b))
    E_states = list(itertools.product([-1, 1], repeat=len(iE)))
    vidx = {s: k for k, s in enumerate(V_states)}
    eidx = {s: k for k, s in enumerate(E_states)}
    P = np.zeros((len(V_states), len(E_states)))
    for s in itertools.product([-1, 1], repeat=N): # ← バッファを含む全 N スピン
        s = np.array(s)
        w = np.exp(K * np.sum(s[:-1] * s[1:]))       # 開放端・最近接。bufferのスピンの影響も組み込んでいる。
        P[vidx[tuple(s[iV])], eidx[tuple(s[iE])]] += w # ← 記録するのは v と e だけ。ループはbufferも含む全スピンで回しているので、buffer は自動的に周辺化される。
    return P / P.sum(), np.array(V_states)

def mutual_info_HE(lam, P_VE, V):
    """
    フィルター Λ によって作られる粗視化スピン H と環境 E の相互情報 I(H:E)を厳密に計算する関数。
    H は V から確率的写像で作られる
    """
    a = V @ lam                                   # Λ·v  配列の形は(4,2) @ (2,) で出力形は (4,) 
    p_hp = 1.0 / (1.0 + np.exp(-2 * a))           # P(h=+1|v)
    P_hv = np.stack([p_hp, 1 - p_hp], axis=1)     # [P(h=+1|v), P(h=-1|v)=1-P(h=+1|v)]の表を作成してる。
    P_HE = P_hv.T @ P_VE                          # P(h, e) つまり、相互情報量の分子部分
    P_H = P_HE.sum(1, keepdims=True)
    P_E = P_HE.sum(0, keepdims=True)
    m = P_HE > 0                                  # P(h, e) が 0 でない要素のマスク。対数の計算で 0 を避けるため。
    return np.sum(P_HE[m] * np.log(P_HE[m] / (P_H @ P_E)[m]))

def optimize_filter(P_VE, V, seed=0, lam_max=10.0):
    """I_Λ(H:E) を最大化する粗視化フィルタ Λ を求める。

    -I(H:E) を目的関数として、ボックス制約 |λ_k| <= lam_max の下で
    L-BFGS-B により最小化する。初期値 Λ0 は N(0, 0.3^2) から乱数で生成する。

    Args:
        P_VE: 同時分布 P(v, e)。形は (2^b, 2^{2 n_env})。joint_V_E の戻り値。
        V: V の全状態。形は (2^b, b)。行の並びは P_VE の行と一致させる。
        seed: 初期値 Λ0 を生成する乱数シード。
        lam_max: 各成分 λ_k の絶対値の上限。

    Returns:
        (lam_opt, I_opt):
            lam_opt: 最適フィルタ Λ*。形は (b,)。
            I_opt: そのときの I(H:E) [nats]。

    Notes:
        - |Λ| を大きくするほど写像が決定論的になり I が増えるため、上限がないと
          発散する。lam_max はそれを抑えるための上限である。
        - Λ と -Λ は同じ I を与える（H のラベル入れ替え）。そのため seed によって
          符号が反転した解が返ることがある。
        - 局所最適解に収束する可能性があるので、複数の seed で試すとよい。
    """
    rng = np.random.default_rng(seed)
    lam0 = rng.normal(scale=0.3, size=V.shape[1])
    # |Λ| は大きいほど決定論的写像に近づき MI が上がるので上限を設ける
    res = minimize(lambda l: -mutual_info_HE(l, P_VE, V), lam0,
                   bounds=[(-lam_max, lam_max)] * V.shape[1], method="L-BFGS-B")
    return res.x, -res.fun

if __name__ == "__main__":
    K, n_buf, n_env = 0.6, 1, 3
    for b, filters in [(2, [("ブロックスピン(1,1)", [1, 1]), ("デシメーション(1,0)", [1, 0]),
                            ("反対称(1,-1)", [1, -1])]),
                       (3, [("多数決(1,1,1)", [1, 1, 1]), ("中央デシメ(0,1,0)", [0, 1, 0]),
                            ("端デシメ(1,0,0)", [1, 0, 0])])]:
        P_VE, V = joint_V_E(K, n_buf, n_env, b)
        PV, PE = P_VE.sum(1, keepdims=True), P_VE.sum(0, keepdims=True)
        m = P_VE > 0
        I_VE = np.sum(P_VE[m] * np.log(P_VE[m] / (PV @ PE)[m])) # 相互情報量 I(V:E) を計算。この量がI(H:E)の理論上の上限となる。
        print(f"=== ブロック幅 b={b}, K={K}, buffer={n_buf}, env={n_env}x2 ===")
        print(f"上限 I(V:E) = {I_VE:.5f} nats")
        for seed in range(3):
            lam, I = optimize_filter(P_VE, V, seed)
            print(f"  最適化 seed={seed}: Λ = {np.round(lam, 2)},  I(H:E) = {I:.5f}")
        for name, lam in filters:
            I = mutual_info_HE(10 * np.array(lam, float), P_VE, V)
            print(f"  手動 {name}: I(H:E) = {I:.5f}")
        print()
