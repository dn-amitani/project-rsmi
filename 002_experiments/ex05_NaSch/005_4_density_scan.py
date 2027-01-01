"""Fit frozen six-state P4 encoders and independent joint-environment critics."""

import argparse
import importlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from nasch_p3_report import _csv
from nasch_p4_data import CASES, OUT, case_name
from rsmi.nasch_coupling import shuffle_cars

p3 = importlib.import_module("005_3_multiscale")
SEEDS = (5401, 5402, 5403)
UPDATES = 400


def windows(pools, split, size, shape, seed, run=None):
    rng = np.random.default_rng(seed)
    rows = []
    for p in pools.values():
        if run is None:
            pool = np.asarray(p[split])
            rows.append(pool[rng.random((size // len(pools), len(pool))).argsort(1)[:, :4]])
        elif run in p["test"]:
            pool = np.asarray(p["ref"])
            neg = pool[rng.random((size, len(pool))).argsort(1)[:, :3]]
            rows.append(np.column_stack((np.full(size, run), neg)))
    r = np.concatenate(rows)
    return r, rng.integers(10, shape[1]-10, r.shape), rng.integers(shape[2], size=r.shape)


def gather(v, coords, width, objective):
    r, t, i = coords
    n = v.shape[2]
    x = v[r[:, :1], t[:, :1], (i[:, :1] + np.arange(width)) % n]
    if objective == "space":
        offsets = np.r_[np.arange(-10, -2), width + np.arange(2, 10)]
        y = v[r[..., None], t[..., None], (i[..., None] + offsets) % n]
    else:
        y = v[r[..., None], t[..., None] + p3.LAG, (i[..., None] - p3.DIST) % n]
    return torch.from_numpy(x).long(), torch.from_numpy(y).long()


def codes(x, layers, direct):
    h = [x[:, 0], (x.float().mean(1) + .5).floor().long(),
         p3.reduce_tree(x, layers).flatten()]
    if direct is not None:
        h.append(p3.sample(direct(x)))
    return torch.stack(h, 1)


def joint_nce(weight, h, y):
    # Sum position-specific logits before contrasting the four complete environments.
    m, k = torch.arange(h.shape[1])[:, None, None], torch.arange(y.shape[-1])
    scores = weight[m, h[:, :, None, None], k, y[:, None]].sum(-1)
    return math.log(4) + scores.log_softmax(2)[:, :, 0].mean(0)


def critics(train, val):
    h, y = train
    weight = torch.nn.Parameter(torch.zeros(h.shape[1], 6, y.shape[-1], 6))
    opt = torch.optim.Adam([weight], lr=.025)
    best = torch.full((h.shape[1],), -torch.inf)
    saved = weight.detach().clone()
    for step in range(1, UPDATES + 1):
        idx = torch.randint(len(h), (96,))
        opt.zero_grad()
        (-joint_nce(weight, h[idx], y[idx]).sum()).backward()
        opt.step()
        if step % 100 == 0:
            with torch.no_grad():
                value = joint_nce(weight, *val)
                saved = torch.where((value > best)[:, None, None, None], weight, saved)
                best = torch.maximum(best, value)
    return saved


def fit_case(cache, out, length, density):
    name = case_name(length, density)
    dest = out / name
    meta = json.loads((dest / "runs.json").read_text())
    if not meta["check"]["drift_ok"]:
        print(name, "excluded: flow drift", flush=True)
        return
    v0 = np.load(cache / f"{name}.npy", mmap_mode="r")
    pools, seed = meta["splits"], meta["sim_seed"]
    train, val = [windows(pools, k, size, v0.shape, seed+j)
                  for k, size, j in (("train", 16384, 3), ("val", 1024, 4))]
    tests = {r: windows(pools, "test", 1024, v0.shape, [seed, r, 5], r)
             for p in pools.values() for r in p["test"]}
    widths = (2, 4, 8) if length == 1000 else (2, 4, 8, 16, 32)
    rows = []
    for order in ("real", "shuffled"):
        v = v0 if order == "real" else shuffle_cars(v0, np.random.default_rng(seed+2))
        for obj in ("space", "future"):
            trees = {s: [] for s in SEEDS}
            for w in widths:
                tr, va = (gather(v, c, w, obj) for c in (train, val))
                te = {r: gather(v, c, w, obj) for r, c in tests.items()} if w >= 8 else {}
                for s, layers in trees.items():
                    layers.append(p3.fit(tr, va, w, layers, False, s*10+w, UPDATES))
                    if w < 8:
                        continue
                    direct = (p3.fit(tr, va, w, [], True, s*10+w, UPDATES)
                              if length == 4000 else None)
                    methods = ["rear", "mean", "multi"] + (["direct"] if direct else [])
                    torch.manual_seed(s*100+w)
                    h, hv = codes(tr[0], layers, direct), codes(va[0], layers, direct)
                    weight = critics((h, tr[1]), (hv, va[1]))
                    colors = torch.stack([torch.stack([tr[0][h[:, m] == a].float().mean()
                                                       for a in range(6)]) for m in range(len(methods))])
                    tag = f"{order}_{obj}_w{w}_s{s}"
                    torch.save(dict(layers=[e.state_dict() for e in layers],
                                    direct=direct.state_dict() if direct else None,
                                    critic=weight, colors=colors), dest / f"{tag}.pt")
                    held = []
                    for r, (x, y) in te.items():
                        ht = codes(x, layers, direct)
                        held.append(ht.numpy().astype(np.int8))
                        for j, (method, score) in enumerate(zip(methods, joint_nce(weight, ht, y))):
                            counts = torch.bincount(ht[:, j], minlength=6).numpy()
                            prob = counts[counts > 0] / len(ht)
                            rows.append(dict(order=order, objective=obj, width=w, seed=s, run=r,
                                             branch=next(b for b,p in pools.items() if r in p["test"]),
                                             method=method, nce=score.item(), entropy=-(prob*np.log(prob)).sum(),
                                             **{f"n{a}": n for a,n in enumerate(counts)}))
                    if order == "real":
                        np.savez_compressed(dest / f"{tag}.npz", runs=list(te), h=held)
    _csv(dest / "scores.csv", rows)
    print(name, "fit complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, default=OUT)
    parser.add_argument("--case", choices=[case_name(*c) for c in CASES])
    args = parser.parse_args()
    torch.set_num_threads(1)
    for case in CASES:
        if args.case in (None, case_name(*case)):
            fit_case(args.cache, args.outdir, *case)
