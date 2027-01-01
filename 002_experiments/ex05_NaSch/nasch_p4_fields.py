"""Evaluate P4 frozen fields on full held-out runs and profile matched windows."""

import argparse
import importlib
import json
from pathlib import Path

import numpy as np
from scipy import fft
import torch

from nasch_p3_report import _csv
from nasch_p4_data import CASES, OUT, case_name
from rsmi.nasch_coupling import ridge

p4 = importlib.import_module("005_4_density_scan")
LOW = 2  # Floor of midpoint of independent pilot speed deciles (0, 5).
K, TAU, NULL = 8, 32, .009  # P1 search domain and largest rounded-up pilot null95.


def iou(raw, image):
    valid = np.isfinite(image) & np.isfinite(raw)
    a, b = raw[valid] <= LOW, image[valid] <= LOW
    union = np.count_nonzero(a | b)
    return (np.count_nonzero(a & b) / union if union else np.nan), union


def wave(image):
    """P1 backward ridge, excluding missing car pairs on the original ring."""
    t, n = image.shape
    valid = np.isfinite(image)
    num = valid.sum(1, keepdims=True)
    mean = np.nansum(image, axis=1, keepdims=True) / np.maximum(num, 1)
    u = np.where(valid, image-mean, 0).astype(np.float32)
    shifts = np.arange(-K, K+1)
    nt = fft.next_fast_len(t + TAU, real=True)

    def sums(a):
        f = fft.rfft2(a, s=(nt, n))
        return fft.irfft2(np.abs(f)**2, s=(nt,n))[:TAU+1, shifts].copy()

    if np.all(valid == valid[:1]):
        pairs = np.array([np.count_nonzero(valid[0] & np.roll(valid[0], k)) for k in shifts])
        denom = (t-np.arange(TAU+1))[:, None] * pairs
    else:
        denom = sums(valid.astype(np.float32)).round()
    if np.min(denom) <= 0:
        return np.nan
    c = sums(u) / denom
    if c[0, K] <= 0:
        return np.nan
    result = ridge(c / c[0, K], NULL)
    k = np.arange(1, result["K_ridge"]+1)
    if not result["detected"]:
        return np.nan
    taus = result["tau_star"][:len(k)]
    return -np.dot(k, taus) / np.dot(taus, taus)


def full_field(blocks, state, direct, seed):
    rng = np.random.default_rng(seed)
    if direct:
        enc = p4.p3.Encoder(blocks.shape[-1], True)
        enc.load_state_dict(state["direct"])
    else:
        tables = [s["net.weight"].softmax(-1).cumsum(-1).numpy() for s in state["layers"]]
    out = np.empty(blocks.shape[:2], dtype=np.int8)
    with torch.no_grad():
        for t in range(0, len(out), 64):
            x = blocks[t:t+64]
            if direct:
                cdf = enc(torch.from_numpy(x.copy()).long()).softmax(-1).cumsum(-1).numpy()
                z = (rng.random((*cdf.shape[:-1], 1)) > cdf[..., :-1]).sum(-1)
            else:
                for table in tables:
                    cdf = table[6*x[..., ::2] + x[..., 1::2]]
                    x = (rng.random((*cdf.shape[:-1], 1)) > cdf[..., :-1]).sum(-1)
                z = x[..., 0]
            out[t:t+64] = z
    return state["colors"][3 if direct else 2].numpy()[out]


def spread(coarse, n, w):
    image = np.full((len(coarse), n), np.nan, dtype=np.float32)
    image[:, :coarse.shape[1]*w] = coarse.repeat(w, axis=1)
    return image


def lengths(raw):
    """Histogram all maximal low-speed stretches, joining the periodic seam."""
    slow = raw <= LOW
    t,n = slow.shape
    hist = np.zeros(n+1, dtype=int)
    hist[n] = np.all(slow, axis=1).sum()
    start = slow & ~np.roll(slow, 1, axis=1)
    ends = ~slow & np.roll(slow, 1, axis=1)
    rows, i = np.where(start)
    _, j = np.where(ends)
    # Starts and ends are ordered per row; a wrapping stretch ends in the next cycle.
    wrap = slow[:, -1]
    end_idx = np.arange(len(i)) + wrap[rows]
    last = np.r_[np.diff(rows) != 0, True] if len(rows) else np.array([], bool)
    end_idx[last & wrap[rows]] -= start.sum(1)[rows[last & wrap[rows]]]
    return hist + np.bincount((j[end_idx]-i) % n, minlength=n+1)


def profiles(raw, coords, labels, width):
    _, t, i = coords
    cars = (i[:, :1] + np.arange(width)) % raw.shape[1]
    x = raw[t[:, :1], cars]
    temporal = np.stack([raw[t[:, :1]+dt, cars].mean(1) for dt in range(-10, 11)], 1)
    grad = x[:, width//2:].mean(1) - x[:, :width//2].mean(1)
    values = np.column_stack((x, temporal, grad, (x==0).mean(1), grad>0, grad<0))
    band = np.floor(x.mean(1)+.5).astype(int)
    key = (x[:, 0].astype(int)*6 + labels)*6 + band
    sums = np.zeros((216, values.shape[1]))
    np.add.at(sums, key, values)
    return np.bincount(key, minlength=216).reshape(6,6,6), sums.reshape(6,6,6,-1)


def evaluate(cache, dest):
    meta = json.loads((dest / "runs.json").read_text())
    if not meta["check"]["drift_ok"]:
        return
    v = np.load(cache / f"{dest.name}.npy", mmap_mode="r")
    seed, pools = meta["sim_seed"], meta["splits"]
    runs = sorted(r for p in pools.values() for r in p["test"])
    fields, snapshot, bands = [], {}, {}
    for r in runs:
        bands[r] = lengths(v[r])
    np.savez_compressed(dest / "low_lengths.npz", runs=runs, hist=list(bands.values()))
    for w in ((8,) if meta["length"] == 1000 else (8,16,32)):
        base = {}
        for r in runs:
            n = v.shape[2]
            blocks = v[r, :, :n//w*w].reshape(len(v[r]), -1, w)
            raw = spread(blocks.reshape(len(v[r]), -1), n, 1)
            mean = spread(blocks.mean(-1), n, w)
            base[r] = wave(raw)
            overlap, union = iou(raw, mean)
            fields.append(dict(width=w, objective="both", method="mean", seed=0, run=r,
                               iou=overlap, union=union, raw_wave=base[r], wave=wave(mean)))
            if r == runs[0]:
                snapshot.update(raw=v[r,:256], **{f"mean{w}": mean[:256].copy()})
        for obj in ("space", "future"):
            for s in p4.SEEDS:
                tag = f"real_{obj}_w{w}_s{s}"
                state = torch.load(dest / f"{tag}.pt", weights_only=True)
                with np.load(dest / f"{tag}.npz") as saved:
                    held = dict(zip(saved["runs"], saved["h"]))
                for j, method in enumerate(["multi"] + (["direct"] if state["direct"] else []), 2):
                    counts, totals = [], []
                    for r in runs:
                        coords = p4.windows(pools, "test", 1024, v.shape, [seed,r,5], r)
                        c, z = profiles(v[r], coords, held[r][:,j], w)
                        counts.append(c)
                        totals.append(z)
                        blocks = v[r,:,:n//w*w].reshape(len(v[r]), -1, w)
                        coarse = full_field(blocks, state, j==3, [seed,s,r,w,j])
                        image = spread(coarse, n, w)
                        overlap, union = iou(v[r], image)
                        raw_wave = base[r] if np.isfinite(coarse).all() else wave(
                            np.where(np.isfinite(image), v[r], np.nan))
                        fields.append(dict(width=w, objective=obj, method=method, seed=s, run=r,
                                           iou=overlap, union=union, raw_wave=raw_wave, wave=wave(image)))
                        if r == runs[0] and s == p4.SEEDS[0]:
                            snapshot[f"{obj}_{method}{w}"] = image[:256].copy()
                    np.savez_compressed(dest / f"{tag}_{method}_profile.npz", runs=runs,
                                        counts=counts, sums=np.sum(totals, axis=0))
    _csv(dest / "fields.csv", fields)
    np.savez_compressed(dest / "snapshot.npz", **snapshot)
    print(dest.name, "fields complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, default=OUT)
    parser.add_argument("--case", choices=[case_name(*c) for c in CASES])
    args = parser.parse_args()
    torch.set_num_threads(1)
    for case in CASES:
        name = case_name(*case)
        if args.case in (None, name):
            evaluate(args.cache, args.outdir / name)
