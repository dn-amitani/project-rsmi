"""Generate the independent P4 trajectories; cache velocities outside the repository."""

import argparse
import json
from pathlib import Path

import numpy as np

from nasch_stationarity import branch_check, split_runs
from rsmi.nasch import simulate


SCAN = (7, 10, 12, 13, 14, 15, 16, 18, 22, 30)
DEEP = (7, 15, 30)
CASES = [(1000, d) for d in SCAN] + [(4000, d) for d in DEEP]
OUT = Path(__file__).parent / "out/p4"


def case_name(length, density):
    return f"L{length}_r{density:02}"


def generate(cache, out, length, density, burn=10000):
    name = case_name(length, density)
    seed = 5400000 + 100 * length + density
    tr = simulate(length, length * density // 100, ["jam", "homog"] * 32,
                  burn=burn, steps=4096, rng=np.random.default_rng(seed), jam_every=burn+4097)
    check = branch_check(tr, burn)
    pools = split_runs(tr.init, check["branch_ok"], np.random.default_rng(seed + 1))
    dest = out / name
    dest.mkdir(parents=True, exist_ok=True)
    meta = dict(length=length, rho=density / 100, sim_seed=seed, burn=burn, steps=4096,
                check=check, splits={b: {k: a.tolist() for k, a in p.items()}
                                     for b, p in pools.items()},
                flow=tr.flow[:, burn:].mean(1).tolist())
    np.save(cache / name, tr.v)
    (dest / "runs.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(name, check, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, default=OUT)
    parser.add_argument("--extended", action="store_true",
                        help="Repeat failed large-ring drift checks once with burn=40000.")
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    for length, density in CASES:
        if not args.extended:
            generate(args.cache, args.outdir, length, density)
        elif length == 4000:
            original = args.outdir / case_name(length, density) / "runs.json"
            if not json.loads(original.read_text())["check"]["drift_ok"]:
                cache = args.cache / "extended"
                cache.mkdir(exist_ok=True)
                generate(cache, args.outdir / "extended", length, density, 40000)
