"""P2: train and evaluate one-step car-order encoders on independent NaSch runs."""

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from nasch_stationarity import branch_check
from rsmi.nasch import simulate
from rsmi.training import gumbel_temperature


METHODS = ("sample6", "mean", "rear", "front", "sample2", "mode6", "mode2")
SIDES = ("both", "back", "front")
K = 4
UPDATES = 400
BURN, STEPS = 10000, 4096


def split_runs(inits, branch_ok, rng):
    ids = np.arange(len(inits))
    pools = {}
    for kind in ("jam", "homog") if branch_ok else ("jam",):
        train, val, test, ref = np.split(rng.permutation(ids[inits == kind]), [16, 20, 28])
        pools[kind] = dict(train=train, val=val, test=test, ref=ref)
    return pools


def windows(v, runs, t, i, tau, b):
    n = v.shape[-1]
    pair = 6 * v[runs, t, i] + v[runs, t, (i + 1) % n]
    k = np.arange(1, 9) + b
    indices = (i[..., None] + np.r_[-k, 1 + k]) % n
    env = v[runs[..., None], t[..., None] + tau, indices]
    return pair, env


def batch(v, pools, split, rng, size, tau, b, target=None):
    # One query and K candidate environments. All candidates come from distinct
    # runs of the same initial condition; only column zero is the true future.
    if target is None:
        pool = tuple(pools.values())[rng.integers(len(pools))][split]
        runs = pool[rng.random((size, len(pool))).argsort(axis=1)[:, :K]]
    else:
        ref = next(p["ref"] for p in pools.values() if target in p["test"])
        neg = ref[rng.random((size, len(ref))).argsort(axis=1)[:, :K-1]]
        runs = np.column_stack((np.full(size, target), neg))
    t = rng.integers(v.shape[1] - tau, size=runs.shape)
    i = rng.integers(v.shape[2], size=runs.shape)
    pair, env = windows(v, runs, t, i, tau, b)
    return (torch.from_numpy(pair[:, 0].astype(np.int64)),
            F.one_hot(torch.from_numpy(env.astype(np.int64)), 6).float().flatten(-2))


class Critics(nn.Module):
    """Independent additive position/velocity scores for each method and side."""

    def __init__(self, methods, sides):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(96, methods, sides, 6))
        mask = torch.ones(96, 1, sides, 1)
        if sides == 3:
            mask[48:, :, 1] = 0
            mask[:48, :, 2] = 0
        self.register_buffer("mask", mask)

    def forward(self, h, env):
        w = self.weight * self.mask
        scores = (env @ w.flatten(1)).unflatten(-1, w.shape[1:])
        scores = (scores * h[:, None, :, None, :]).sum(-1)
        return math.log(K) + scores.log_softmax(dim=1)[:, 0]


def categorical(logits, pair, temp):
    z = logits[pair]
    if temp is not None:
        return F.gumbel_softmax(z, tau=temp)
    return F.one_hot(torch.multinomial(z.softmax(-1), 1).squeeze(-1), z.shape[-1]).float()


def fit_encoder(v, pools, tau, b, states, seed):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    logits = nn.Parameter(torch.randn(36, states) * 0.15)
    critic = Critics(1, 1)
    opt = torch.optim.Adam([logits, critic.weight], lr=0.025)
    best = -math.inf
    for step in range(1, UPDATES + 1):
        pair, env = batch(v, pools, "train", rng, 96, tau, b)
        h = categorical(logits, pair, gumbel_temperature(step-1, UPDATES, 1., 0.15))
        score = critic(F.pad(h, (0, 6-states))[:, None], env).mean()
        opt.zero_grad()
        (-score).backward()
        opt.step()
        if step % 100 == 0:
            with torch.no_grad():
                val = np.random.default_rng(seed + 1)
                vals = []
                for _ in range(12):
                    pair, env = batch(v, pools, "val", val, 128, tau, b)
                    h = categorical(logits, pair, None)
                    vals.append(critic(F.pad(h, (0, 6-states))[:, None], env).mean())
                value = torch.stack(vals).mean().item()
                if value > best:
                    best, chosen = value, logits.detach().clone()
    return chosen


def codes(pair, l6, l2):
    rear, front = pair // 6, pair % 6
    ids = torch.stack((categorical(l6, pair, None).argmax(-1), (rear+front+1)//2,
                       rear, front, categorical(l2, pair, None).argmax(-1),
                       l6[pair].argmax(-1), l2[pair].argmax(-1)), dim=1)
    return F.one_hot(ids, 6).float()


def evaluate(v, pools, tau, b, l6, l2, seed):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    critic = Critics(len(METHODS), len(SIDES))
    opt = torch.optim.Adam(critic.parameters(), lr=0.012)
    best = torch.full((len(METHODS), len(SIDES)), -torch.inf)
    saved = critic.weight.detach().clone()
    for step in range(1, UPDATES + 1):
        pair, env = batch(v, pools, "train", rng, 64, tau, b)
        value = critic(codes(pair, l6, l2), env).mean(0).sum()
        opt.zero_grad()
        (-value).backward()
        opt.step()
        if step % 100 == 0:
            with torch.no_grad():
                val = np.random.default_rng(seed + 1)
                vals = []
                for _ in range(12):
                    pair, env = batch(v, pools, "val", val, 128, tau, b)
                    vals.append(critic(codes(pair, l6, l2), env).mean(0))
                score = torch.stack(vals).mean(0)
                saved = torch.where((score > best)[None, :, :, None], critic.weight, saved)
                best = torch.maximum(best, score)
    with torch.no_grad():
        critic.weight.copy_(saved)
        run_scores = []
        counts = np.zeros(36, dtype=int)
        for p in pools.values():
            for run in p["test"]:
                test = np.random.default_rng([seed, int(run), 1])
                vals = []
                for _ in range(16):
                    pair, env = batch(v, pools, "test", test, 128, tau, b, target=run)
                    vals.append(critic(codes(pair, l6, l2), env).mean(0))
                    counts += np.bincount(pair.numpy(), minlength=36)
                run_scores.append(torch.stack(vals).mean(0).numpy())
    return np.stack(run_scores), counts


def assignment_plot(path, probs, counts):
    fig, axes = plt.subplots(1, 7, figsize=(14, 2.5), sharey=True)
    for a, ax in enumerate(axes):
        data = probs[:, a] if a < 6 else counts / counts.sum()
        ax.imshow(data.reshape(6, 6), origin="lower", vmin=0, vmax=1)
        ax.set_title(f"P(h={a} | pair)" if a < 6 else "pair frequency")
        ax.set_xticks(range(6))
    axes[0].set_ylabel("rear speed")
    fig.supxlabel("front speed (color scale: 0 to 1)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def gain_plot(path, rows):
    fig, axes = plt.subplots(2, 2, figsize=(9, 6), sharex=True)
    for i, rho in enumerate((0.07, 0.15)):
        for j, tau in enumerate((1, 10)):
            ax = axes[i, j]
            for offset, order in ((-0.04, "real"), (0.04, "shuffled")):
                sel = [r for r in rows if (r["rho"], r["tau"], r["order"], r["method"], r["side"])
                       == (rho, tau, order, "sample6", "both")]
                x = np.array([r["b"] for r in sel]) + offset
                y = np.array([r["delta_mean"] for r in sel])
                ax.errorbar(x, y, yerr=[y-[r["ci_low"] for r in sel],
                                        [r["ci_high"] for r in sel]-y], fmt="o-", label=order)
            ax.axhline(0, color="gray", lw=1)
            ax.set_title(f"rho={rho}, delay={tau}")
            ax.set_xticks([0, 1, 2])
    axes[0, 0].legend()
    fig.supxlabel("buffer (cars per side)")
    fig.supylabel("learned minus representative speed (nats)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", type=Path, default=Path(__file__).parent / "out/p2_car_pair")
    parser.add_argument("--seed", type=int, default=52005)
    args = parser.parse_args()
    out = args.outdir
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    rows = []
    meta = dict(seed=args.seed, L=1000, burn=BURN, steps=STEPS, updates=UPDATES,
                candidates=K, methods=METHODS, sides=SIDES, densities={})
    for d, rho in enumerate((0.07, 0.15)):
        seed = args.seed + d * 10000
        tr = simulate(1000, round(1000*rho), ["jam", "homog"]*32, burn=BURN, steps=STEPS,
                      rng=np.random.default_rng(seed))
        check = branch_check(tr, BURN)
        if not check["drift_ok"]:
            raise RuntimeError(f"rho={rho}: nonstationary flow: {check}")
        pools = split_runs(tr.init, check["branch_ok"], np.random.default_rng(seed+1))
        meta["densities"][rho] = dict(check=check, splits={
            k: {s: ids.tolist() for s, ids in p.items()} for k, p in pools.items()})
        boot_rng = np.random.default_rng(seed+2)
        boot = np.concatenate([8*j + boot_rng.integers(8, size=(2000, 8))
                               for j in range(len(pools))], axis=1)
        perm = np.random.default_rng(seed+3).random((len(tr.v), 1, tr.v.shape[2])).argsort(-1)
        for order in ("real", "shuffled"):
            v = tr.v if order == "real" else np.take_along_axis(tr.v, perm, axis=2)
            for tau in (1, 10):
                for b in (0, 1, 2):
                    key = f"r{round(rho*100):02d}_{order}_t{tau}_b{b}"
                    l6, l2 = [fit_encoder(v, pools, tau, b, k, seed+10+k) for k in (6, 2)]
                    scores, counts = evaluate(v, pools, tau, b, l6, l2, seed+20)
                    prob = l6.softmax(-1).numpy()
                    np.savez_compressed(out / f"{key}.npz", prob6=prob, prob2=l2.softmax(-1).numpy(),
                                        counts=counts, run_scores=scores)
                    assignment_plot(out / f"{key}.png", prob, counts)
                    delta = scores - scores[:, 1:2]
                    lo, hi = np.quantile(delta[boot].mean(1), [0.025, 0.975], axis=0)
                    for m, method in enumerate(METHODS):
                        for s, side in enumerate(SIDES):
                            rows.append(dict(rho=rho, order=order, tau=tau, b=b, method=method,
                                             side=side, n=len(scores), nce=scores[:, m, s].mean(),
                                             delta_mean=delta[:, m, s].mean(),
                                             ci_low=lo[m, s], ci_high=hi[m, s]))
                    print(f"{key}: delta={delta[:, 0, 0].mean():.4f} "
                          f"[{lo[0, 0]:.4f}, {hi[0, 0]:.4f}]", flush=True)
    with (out / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (out / "config.json").write_text(json.dumps(meta, indent=2) + "\n")
    gain_plot(out / "buffer_gain.png", rows)


if __name__ == "__main__":
    main()
