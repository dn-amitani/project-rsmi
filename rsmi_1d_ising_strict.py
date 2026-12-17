# %% 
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
    """P(v, e) を厳密に計算（バッファは周辺化）"""
    N = 2 * n_env + 2 * n_buf + b
    iV = list(range(n_env + n_buf, n_env + n_buf + b))
    iE = list(range(n_env)) + list(range(N - n_env, N))
    V_states = list(itertools.product([-1, 1], repeat=b))
    E_states = list(itertools.product([-1, 1], repeat=len(iE)))
    vidx = {s: k for k, s in enumerate(V_states)}
    eidx = {s: k for k, s in enumerate(E_states)}
    P = np.zeros((len(V_states), len(E_states)))
    for s in itertools.product([-1, 1], repeat=N):
        s = np.array(s)
        w = np.exp(K * np.sum(s[:-1] * s[1:]))       # 開放端・最近接
        P[vidx[tuple(s[iV])], eidx[tuple(s[iE])]] += w
    return P / P.sum(), np.array(V_states)

def mutual_info_HE(lam, P_VE, V):
    """I(H:E) [nats]。H は V から確率的写像で作られる"""
    a = V @ lam                                   # Λ·v
    p_hp = 1.0 / (1.0 + np.exp(-2 * a))           # P(h=+1|v)
    P_hv = np.stack([p_hp, 1 - p_hp], axis=1)     # (v, h)
    P_HE = P_hv.T @ P_VE                          # (h, e)
    P_H = P_HE.sum(1, keepdims=True)
    P_E = P_HE.sum(0, keepdims=True)
    m = P_HE > 0
    return np.sum(P_HE[m] * np.log(P_HE[m] / (P_H @ P_E)[m]))

def optimize_filter(P_VE, V, seed=0, lam_max=10.0):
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
        I_VE = np.sum(P_VE[m] * np.log(P_VE[m] / (PV @ PE)[m]))
        print(f"=== ブロック幅 b={b}, K={K}, buffer={n_buf}, env={n_env}x2 ===")
        print(f"上限 I(V:E) = {I_VE:.5f} nats")
        for seed in range(3):
            lam, I = optimize_filter(P_VE, V, seed)
            print(f"  最適化 seed={seed}: Λ = {np.round(lam, 2)},  I(H:E) = {I:.5f}")
        for name, lam in filters:
            I = mutual_info_HE(10 * np.array(lam, float), P_VE, V)
            print(f"  手動 {name}: I(H:E) = {I:.5f}")
        print()

# %%