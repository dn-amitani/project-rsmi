"""難しさ①：Swendsen–Wang クラスター更新による 2 次元イジング模型のサンプリング。"""

from __future__ import annotations

import math
import time

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


class IsingSwendsenWang:
    """
    周期境界の L×L イジング模型を Swendsen–Wang クラスター更新でサンプリングする。

    重みの比 e^{-βΔH} しか使わないので、分配関数 Z を知らなくてよい。
    1 回のスイープは次の 3 段階:
      1. 同じ向きの隣接スピン間に、確率 p = 1 - e^{-2β} でボンドを張る
      2. ボンドでつながったスピンをまとめて「クラスター」にする
      3. 各クラスターを確率 1/2 で丸ごと反転する
    """

    def __init__(self, lattice_size: int, beta: float, rng: np.random.Generator):
        self.L = lattice_size
        self.rng = rng
        self.bond_probability = 1.0 - math.exp(-2.0 * beta)

        # 初期状態はランダムな ±1
        self.spins = rng.choice(np.array([-1, 1], dtype=np.int8), size=(lattice_size, lattice_size))

        # 各サイトに 0..L*L-1 の通し番号をつけ、右隣・下隣の番号を前計算しておく
        # （np.roll で周期境界条件を表現している）
        site_id = np.arange(lattice_size * lattice_size).reshape(lattice_size, lattice_size)
        self.site_id = site_id.ravel()
        right_neighbor = np.roll(site_id, -1, axis=1).ravel()
        down_neighbor = np.roll(site_id, -1, axis=0).ravel()
        self.neighbors = [right_neighbor, down_neighbor]

    def sweep(self) -> None:
        spins = self.spins.ravel()
        n_sites = spins.size

        # 1. ボンドを張る：(i, j) の組を集める
        bond_from, bond_to = [], []
        for neighbor in self.neighbors:
            same_direction = spins == spins[neighbor]
            accepted = self.rng.random(n_sites) < self.bond_probability
            has_bond = same_direction & accepted
            bond_from.append(self.site_id[has_bond])
            bond_to.append(neighbor[has_bond])
        bond_from = np.concatenate(bond_from)
        bond_to = np.concatenate(bond_to)

        # 2. ボンドをグラフの辺とみなし、連結成分（＝クラスター）を求める
        weights = np.ones(bond_from.size, dtype=np.int8)
        graph = coo_matrix((weights, (bond_from, bond_to)), shape=(n_sites, n_sites))
        n_clusters, cluster_of_site = connected_components(graph, directed=False)

        # 3. クラスターごとに反転するかどうかを決め、各サイトに反映する
        flip_cluster = self.rng.random(n_clusters) < 0.5
        flip_site = flip_cluster[cluster_of_site]
        new_spins = np.where(flip_site, -spins, spins).astype(np.int8)
        self.spins = new_spins.reshape(self.L, self.L)


def generate_configs(
    lattice_size: int,
    beta: float,
    n_configs: int,
    n_burn_in: int,
    n_thin: int,
    rng: np.random.Generator,
    verbose: bool = True,
) -> np.ndarray:
    """熱平衡化（burn-in）後、n_thin スイープごとに 1 枚ずつ配位を保存する。

    戻り値の形は (n_configs, L, L)、値は ±1。
    """
    mc = IsingSwendsenWang(lattice_size, beta, rng)

    # burn-in：初期状態の記憶を消す
    for _ in range(n_burn_in):
        mc.sweep()

    configs = np.empty((n_configs, lattice_size, lattice_size), dtype=np.int8)
    report_every = max(1, n_configs // 5)
    start_time = time.time()
    for k in range(n_configs):
        # 間引き：連続するサンプル間の相関を減らす
        for _ in range(n_thin):
            mc.sweep()
        configs[k] = mc.spins

        if verbose and (k + 1) % report_every == 0:
            elapsed = time.time() - start_time
            print(f"    MC: {k + 1:5d}/{n_configs} configs  ({elapsed:.1f}s)")
    return configs
