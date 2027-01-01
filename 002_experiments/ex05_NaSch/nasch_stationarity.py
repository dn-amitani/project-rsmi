"""車列実験で共通の定常性判定とラン分割。"""

import numpy as np


def split_runs(inits, branch_ok, rng):
    ids = np.arange(len(inits))
    pools = {}
    for kind in ("jam", "homog") if branch_ok else ("jam",):
        train, val, test, ref = np.split(rng.permutation(ids[inits == kind]), [16, 20, 28])
        pools[kind] = dict(train=train, val=val, test=test, ref=ref)
    return pools


def branch_check(tr, burn: int) -> dict:
    """初期条件間の平均流量と測定区間前後半のドリフトを3標準誤差で判定する。"""
    flow = tr.flow[:, burn:]
    j = flow.mean(1)
    out = {}
    if len(set(tr.init)) == 2:
        a, b = j[tr.init == "jam"], j[tr.init == "homog"]
        diff = a.mean() - b.mean()
        se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
        out.update(flow_jam=a.mean(), flow_homog=b.mean(), branch_diff=diff, branch_se=se,
                   branch_ok=bool(abs(diff) <= 3 * se + 1e-12))
    half = flow.shape[1] // 2
    d = flow[:, half:].mean(1) - flow[:, :half].mean(1)
    se = d.std(ddof=1) / np.sqrt(len(d))
    out.update(drift=d.mean(), drift_se=se, drift_ok=bool(abs(d.mean()) <= 3 * se + 1e-12))
    return out
