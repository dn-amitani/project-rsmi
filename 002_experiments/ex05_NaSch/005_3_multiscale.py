"""P3: car-order coarse-graining, predictive scores and full-ring space-time maps."""

import argparse
import copy
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from nasch_stationarity import branch_check, split_runs
from rsmi.nasch import simulate
from rsmi.training import gumbel_temperature


DIST = np.array([1, 4, 8])
LAG = np.array([1, 5, 10])
WIDTHS = (2, 4, 8)
METHODS = (("rear", 1), ("multi", 2), ("multi", 4), ("multi", 8),
           ("direct", 4), ("direct", 8))


def gather(v, runs, t, i):
    n = v.shape[-1]
    x = v[runs[:, :1], t[:, :1], (i[:, :1] + np.arange(8)) % n]
    y = v[runs[..., None], t[..., None] + LAG, (i[..., None] - DIST) % n]
    return torch.from_numpy(x).long(), torch.from_numpy(y).long()


def dataset(v, pools, split, size, seed, target=None):
    rng = np.random.default_rng(seed)
    parts = []
    for p in pools.values():
        if target is None:
            pool = p[split]
            runs = pool[rng.random((size // len(pools), len(pool))).argsort(1)[:, :4]]
        elif target in p["test"]:
            neg = p["ref"][rng.random((size, len(p["ref"]))).argsort(1)[:, :3]]
            runs = np.column_stack((np.full(size, target), neg))
        else:
            continue
        parts.append(gather(v, runs, rng.integers(v.shape[1]-10, size=runs.shape),
                            rng.integers(v.shape[2], size=runs.shape)))
    return tuple(torch.cat(t) for t in zip(*parts))


class Encoder(nn.Module):
    def __init__(self, width, direct=False):
        super().__init__()
        self.direct = direct
        if direct:
            self.net = nn.Sequential(nn.Linear(6*width, 32), nn.Tanh(), nn.Linear(32, 6))
        else:
            self.net = nn.Embedding(36, 6)
            nn.init.normal_(self.net.weight, std=0.15)

    def forward(self, x):
        if self.direct:
            return self.net(F.one_hot(x, 6).flatten(-2).float())
        return self.net(6*x[..., 0] + x[..., 1])


def sample(z):
    return torch.multinomial(z.softmax(-1).reshape(-1, 6), 1).reshape(z.shape[:-1])


@torch.no_grad()
def reduce_tree(x, layers):
    for enc in layers:
        x = sample(enc(x.unflatten(-1, (-1, 2))))
    return x


def fit(train, val, width, children, direct, seed, updates):
    torch.manual_seed(seed)
    enc = Encoder(width, direct)
    weight = nn.Parameter(torch.zeros(6, 6 * train[1].shape[-1]))
    opt = torch.optim.Adam([*enc.parameters(), weight], lr=0.025)
    best = -math.inf
    def score(x, y, temp):
        z = enc(reduce_tree(x[:, :width], children))
        h = F.gumbel_softmax(z, tau=temp) if temp else F.one_hot(sample(z), 6).float()
        scores = ((h @ weight)[:, None] * F.one_hot(y, 6).flatten(-2)).sum(-1)
        return math.log(4) + scores.log_softmax(1)[:, 0].mean()

    for step in range(1, updates+1):
        idx = torch.randint(len(train[0]), (96,))
        s = score(train[0][idx], train[1][idx], gumbel_temperature(step-1, updates, 1., 0.15))
        opt.zero_grad()
        (-s).backward()
        opt.step()
        if step % 100 == 0 or step == updates:
            with torch.no_grad(), torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed+1)
                s = score(*val, None).item()
                if s > best:
                    best, chosen = s, copy.deepcopy(enc)
    return chosen.requires_grad_(False)


@torch.no_grad()
def labels(x, layers, direct):
    code = [x[:, 0]]
    for w, depth in zip(WIDTHS, range(1, 4)):
        code.append(reduce_tree(x[:, :w], layers[:depth]).flatten())
    code.extend(sample(enc(x[:, :w])) for w, enc in zip(WIDTHS[1:], direct))
    return torch.stack(code, 1)


def counts(code, y):
    keys = code[:, :, None]*6 + y[:, None, :]
    offsets = 216*torch.arange(code.shape[1]*3).reshape(1, -1, 3)
    c = torch.bincount((keys+offsets).flatten(), minlength=code.shape[1]*3*216)
    return c.reshape(code.shape[1], 3, 36, 6).double() + 1


def conditional_tables(h, y):
    rear = h[:, :1]
    c = counts(6*rear + h, y)
    base = counts(rear, y)
    return (c / c.sum(-1, keepdim=True)).log(), (base / base.sum(-1, keepdim=True)).log()


def gains(h, y, tab, base):
    rear = h[:, :1]
    m, d = torch.arange(h.shape[1])[:, None], torch.arange(3)
    ll = tab[m, d, (6*rear + h)[:, :, None], y[:, None, :]]
    return (ll - base[0, d, rear, y][:, None]).mean(0)


def nce(weight, h, y):
    # Separate state-by-speed critic for each method and prediction target.
    m = torch.arange(h.shape[1])[:, None, None]
    scores = weight[m, torch.arange(3), h[:, :, None, None], y[:, None]]
    return math.log(4) + scores.log_softmax(2)[:, :, 0].mean(0)


def fit_critics(h, y, hv, yv, updates):
    weight = nn.Parameter(torch.zeros(h.shape[1], 3, 6, 6))
    opt = torch.optim.Adam([weight], lr=0.025)
    best = torch.full(weight.shape[:2], -torch.inf)
    saved = weight.detach().clone()
    for step in range(1, updates+1):
        idx = torch.randint(len(h), (96,))
        loss = -nce(weight, h[idx], y[idx]).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 100 == 0 or step == updates:
            with torch.no_grad():
                value = nce(weight, hv, yv)
                saved = torch.where((value > best)[:, :, None, None], weight, saved)
                best = torch.maximum(best, value)
    return saved


def snapshots(raw, layers, x, h, seed):
    torch.manual_seed(seed)
    z = torch.tensor(raw).long()
    images = [raw.astype(float)]
    archive = {"raw": raw, "sampling_seed": seed}
    for m, (w, enc) in enumerate(zip(WIDTHS, layers), 1):
        z = reduce_tree(z[:, :z.shape[1]//2*2], [enc])
        colors = np.full(6, np.nan)
        for a in range(6):
            speeds = x[h[:, m] == a, :w]
            if speeds.numel():
                colors[a] = speeds.float().mean().item()
        image = np.full(raw.shape, np.nan)
        image[:, :z.shape[1]*w] = np.repeat(colors[z.numpy()], w, axis=1)
        images.append(image)
        archive.update({f"labels{w}": z.numpy(), f"colors{w}": colors})
    return images, archive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", type=Path, default=Path(__file__).parent / "out/p3_multiscale")
    parser.add_argument("--updates", type=int, default=400)
    args = parser.parse_args()
    if args.updates < 1:
        parser.error("--updates must be positive")
    out = args.outdir
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    seeds = [5301, 5302, 5303]
    rows, images = [], {}
    meta = dict(seeds=seeds, updates=args.updates, L=1000, burn=10000, steps=4096, densities={})
    for d, rho in enumerate((0.07, 0.15)):
        seed = 53005 + 10000*d
        tr = simulate(1000, round(1000*rho), ["jam", "homog"]*32, burn=10000, steps=4096,
                      rng=np.random.default_rng(seed))
        check = branch_check(tr, 10000)
        if not check["drift_ok"]:
            raise RuntimeError(f"rho={rho}: nonstationary flow: {check}")
        pools = split_runs(tr.init, check["branch_ok"], np.random.default_rng(seed+1))
        run = min(int(p["test"].min()) for p in pools.values())
        meta["densities"][rho] = dict(check=check, sim_seed=seed, display_run=run, splits={
            k: {s: ids.tolist() for s, ids in p.items()} for k, p in pools.items()})
        perm = np.random.default_rng(seed+2).random((len(tr.v), 1, tr.v.shape[2])).argsort(-1)
        for order in ("real", "shuffled"):
            v = tr.v if order == "real" else np.take_along_axis(tr.v, perm, axis=2)
            train = dataset(v, pools, "train", 65536, seed+3)
            val = dataset(v, pools, "val", 2048, seed+4)
            tests = {int(r): dataset(v, pools, "test", 2048, [seed, int(r), 5], r)
                     for p in pools.values() for r in p["test"]}
            for s in seeds:
                layers, direct = [], []
                for w in WIDTHS:
                    layers.append(fit(train, val, w, layers, False, s*10+w, args.updates))
                    if w > 2:
                        direct.append(fit(train, val, w, [], True, s*10+w, args.updates))
                torch.manual_seed(s)
                h = labels(train[0], layers, direct)
                hv = labels(val[0], layers, direct)
                table, base = conditional_tables(h, train[1][:, 0])
                critic = fit_critics(h, train[1], hv, val[1], args.updates)
                prefix = f"r{round(100*rho):02}_{order}_{s}"
                torch.save(dict(layers=[e.state_dict() for e in layers],
                                direct=[e.state_dict() for e in direct], critic=critic,
                                table=table, base=base), out / f"{prefix}.pt")
                for r, (x, y) in tests.items():
                    ht = labels(x, layers, direct)
                    g, n = gains(ht, y[:, 0], table, base), nce(critic, ht, y)
                    for j, (method, width) in enumerate(METHODS):
                        pairs = ([(method, w) for w in WIDTHS] if method == "rear" else
                                 [(method, width), ("direct", 2)] if width == 2 else [(method, width)])
                        for name, w in pairs:
                            for k, distance in enumerate(DIST):
                                rows.append(dict(rho=rho, order=order, seed=s, run=r,
                                                 branch=str(tr.init[r]), method=name, width=w,
                                                 distance=int(distance), gain=g[j,k].item(),
                                                 nce=n[j,k].item()))
                if s == seeds[0] and order == "real":
                    images[rho], archive = snapshots(v[run, :256], layers, train[0], h, seed+6)
                    np.savez_compressed(out / f"{prefix}_snapshot.npz", **archive)
                print(prefix, "complete", flush=True)
    (out / "config.json").write_text(json.dumps(meta, indent=2) + "\n")
    from nasch_p3_report import report
    report(out, rows, images)


if __name__ == "__main__":
    main()
