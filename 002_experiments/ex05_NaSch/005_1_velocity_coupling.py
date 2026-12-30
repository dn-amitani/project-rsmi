"""P1 予備調査：自由流と基本図の頂点付近で、車どうしの速度の連動はどう変わるか
（exp_design.md §1「P1 追加」）。RSMI は使わない。

    ../../.venv/bin/python 005_1_velocity_coupling.py            # 本設定（数分〜十数分）
    ../../.venv/bin/python 005_1_velocity_coupling.py --quick    # 動作確認（1 分程度）

出力（--outdir、既定 out/p1_coupling/）
    relaxation.png         各密度の流量・最長停止列の時系列（初期条件別）。定常化と枝の確認
    carorder_spacetime.png 車列順の速度時空図（上）と時刻内並べ替え対照（下）
    equal_time_corr.png    等時刻相関 C(r) と並べ替え対照の期待値 −1/(N−1)
    lag_maps.png           C(r, τ) と、後方・前方の遅延ピーク τ*_k
    density_summary.png    流量、m 台平均の分散比 B_m、遅延ピーク強度。自由流との差と 95% 区間
    summary.json / summary.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from rsmi.nasch import simulate
from rsmi.nasch_coupling import (RunSums, bootstrap, decay_length, interval, null_max, ridge,
                                 shuffle_within_time)

FREE = 0.07
CANDIDATES = tuple(round(0.12 + 0.01 * i, 2) for i in range(8))  # 0.12..0.19
JAMMED = (0.20, 0.30)
SHOW_CARS, SHOW_STEPS = 64, 256


def role(rho: float) -> str:
    if np.isclose(rho, FREE):
        return "free"
    if any(np.isclose(rho, c) for c in CANDIDATES):
        return "candidate"
    return "jammed" if rho > max(CANDIDATES) else "other"


def branch_check(tr, burn: int) -> dict:
    """初期条件（jam / homog）間で測定区間の流量が一致するか、前半と後半で流量がずれていないか。"""
    J = tr.flow[:, burn:].mean(1)
    out = {}
    if len(set(tr.init)) == 2:
        a, b = J[tr.init == "jam"], J[tr.init == "homog"]
        diff = a.mean() - b.mean()
        se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
        out.update(flow_jam=a.mean(), flow_homog=b.mean(), branch_diff=diff, branch_se=se,
                   branch_ok=bool(abs(diff) <= 3 * se + 1e-12))
    half = tr.flow.shape[1] - burn
    first, second = tr.flow[:, burn:burn + half // 2].mean(1), tr.flow[:, burn + half // 2:].mean(1)
    d = second - first
    se = d.std(ddof=1) / np.sqrt(len(d))
    out.update(drift=d.mean(), drift_se=se, drift_ok=bool(abs(d.mean()) <= 3 * se + 1e-12))
    return out


def run_density(rho, args, rng_sim, rng_ana):
    N = int(round(rho * args.L))
    inits = np.array(["jam", "homog"] * (args.runs // 2))
    t0 = time.time()
    tr = simulate(args.L, N, inits, v_max=args.vmax, p=args.p, burn=args.burn, steps=args.steps,
                  rng=rng_sim)
    chk = branch_check(tr, args.burn)
    use = np.ones(len(inits), dtype=bool)
    if not chk.get("branch_ok", True):  # 異なる定常枝は混ぜない：渋滞初期のランだけ使う
        use = inits == "jam"
    J = tr.flow[use, args.burn:].mean(1)
    sums, u = RunSums.from_velocity(tr.v[use], J, tau_max=args.tau_max, r_max=args.r_max, ms=args.ms)
    null = null_max(u, args.tau_max, args.r_max, args.n_perm, rng_ana)
    del u
    v_show = tr.v[0, :SHOW_STEPS]
    sums.extra = {
        "rho": rho, "N": N, "role": role(rho), "check": chk, "runs_used": int(use.sum()),
        "used_inits": sorted(set(inits[use])), "null95": float(np.quantile(null, 0.95)),
        "show": v_show[:, :SHOW_CARS],
        "show_shuffled": shuffle_within_time(v_show, rng_ana)[:, :SHOW_CARS],
        "flow_t": {k: tr.flow[inits == k].mean(0) for k in set(inits)},
        "jam_t": {k: tr.longest_jam[inits == k].mean(0) for k in set(inits)},
        "jam_every": tr.jam_every,
    }
    print(f"rho={rho:.2f} N={N:4d} J={J.mean():.4f}  runs={use.sum()}  "
          f"branch_ok={chk.get('branch_ok')} drift_ok={chk['drift_ok']}  "
          f"null95={sums.extra['null95']:.4f}  ({time.time() - t0:.1f}s)", flush=True)
    return sums


def analyse(all_sums, args, rng):
    ref = next(s for s in all_sums if s.extra["role"] == "free")
    results = []
    for s in all_sums:
        st = s.stats()
        res = {"rho": s.extra["rho"], "N": s.N, "role": s.extra["role"], "runs": s.R,
               "check": s.extra["check"], "null95": s.extra["null95"], "defined": st["defined"],
               "flow": st["flow"], "var": st["var"]}
        if not st["defined"]:
            results.append((res, st, None, None))
            continue
        boot = bootstrap(s, args.n_boot, rng)
        ci = {k: interval(x) for k, x in boot.items()}
        for k, name in ((m, f"B{m}") for m in s.ms):
            res[name] = float(st["B"][s.ms.index(k)])
            res[name + "_ci"] = [float(c) for c in ci[name]]
        for k in ("L_back", "excess_back", "asym"):
            res[k], res[k + "_ci"] = float(st[k]), [float(c) for c in ci[k]]
        res["back"] = {k: st[k].tolist() for k in ("P_back", "C_eq_k", "tau_back")}
        res["fwd"] = {"P_fwd": st["P_fwd"].tolist(), "tau_fwd": st["tau_fwd"].tolist()}
        res["tau_back_ci"] = np.stack(ci["tau_back"]).T.tolist()
        rb = ridge(st["C_map"], s.extra["null95"], "back", args.k_min)
        rf = ridge(st["C_map"], s.extra["null95"], "fwd", args.k_min)
        res["ridge_back"] = {"K_ridge": rb["K_ridge"], "detected": rb["detected"],
                             "tau_star": rb["tau_star"].tolist(), "resolved": rb["resolved"].tolist()}
        res["ridge_fwd"] = {"K_ridge": rf["K_ridge"], "detected": rf["detected"]}
        res["decay"] = decay_length(st["C_eq"], ci["C_eq"][0], s.N)
        if s is not ref:
            d = bootstrap(s, args.n_boot, rng, ref=ref)
            res["diff_vs_free"] = {k: {"est": float(res[k] - ref_res(ref, k)),
                                       "ci": [float(c) for c in interval(d[k])]}
                                   for k in ("B8", "L_back", "excess_back", "asym") if k in d}
            res["diff_vs_free"]["P_back"] = {
                "est": (st["P_back"] - ref.stats()["P_back"]).tolist(),
                "ci": np.stack(interval(d["P_back"])).T.tolist()}
            res["verdict"] = verdict(res["diff_vs_free"])
        results.append((res, st, ci, rb))
    return results


def ref_res(ref: RunSums, key: str) -> float:
    st = ref.stats()
    return float(st["B"][ref.ms.index(8)]) if key == "B8" else float(st[key])


def excludes_zero(ci) -> bool:
    return ci[0] > 0 or ci[1] < 0


def verdict(diff: dict) -> str:
    sim = "B8" in diff and excludes_zero(diff["B8"]["ci"])
    lag = "L_back" in diff and excludes_zero(diff["L_back"]["ci"])
    return {(True, False): "simultaneous only", (False, True): "lagged only",
            (True, True): "both", (False, False): "not resolved"}[(sim, lag)]


# ---------------------------------------------------------------------------- 図
def plot_relaxation(all_sums, args, path):
    n = len(all_sums)
    fig, axes = plt.subplots(2, n, figsize=(2.2 * n, 5), sharex=True, squeeze=False)
    for j, s in enumerate(all_sums):
        e = s.extra
        for k, col in (("jam", "tab:red"), ("homog", "tab:blue")):
            if k in e["flow_t"]:
                f = e["flow_t"][k]
                w = max(1, len(f) // 200)
                axes[0, j].plot(np.arange(len(f))[::w], f[::w], color=col, lw=0.8, label=k)
                lj = e["jam_t"][k]
                axes[1, j].plot(np.arange(len(lj)) * e["jam_every"], lj, color=col, lw=0.8)
        for ax in axes[:, j]:
            ax.axvline(args.burn, color="k", ls=":", lw=0.8)
        axes[0, j].set_title(f"rho={e['rho']:.2f}", fontsize=9)
    axes[0, 0].set_ylabel("flow J (run mean)")
    axes[1, 0].set_ylabel("longest stopped\ncluster [cars]")
    axes[0, 0].legend(fontsize=7)
    for ax in axes[1]:
        ax.set_xlabel("step")
    fig.suptitle("Relaxation by initial condition (dotted: end of burn-in)")
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def plot_spacetime(all_sums, args, path):
    n = len(all_sums)
    fig, axes = plt.subplots(2, n, figsize=(1.6 * n, 7), sharey=True, squeeze=False)
    for j, s in enumerate(all_sums):
        for i, key in enumerate(("show", "show_shuffled")):
            im = axes[i, j].imshow(s.extra[key], aspect="auto", cmap="viridis", vmin=0, vmax=args.vmax,
                                   interpolation="nearest")
        axes[0, j].set_title(f"rho={s.extra['rho']:.2f}", fontsize=9)
        axes[1, j].set_xlabel("car index i\n(leader = i+1)", fontsize=8)
    axes[0, 0].set_ylabel("actual order\n time t [step]")
    axes[1, 0].set_ylabel("shuffled within each t\n time t [step]")
    fig.colorbar(im, ax=axes, label="speed v", shrink=0.6)
    fig.suptitle(f"Car-order space-time (run 0, first {SHOW_CARS} cars, {SHOW_STEPS} steps)")
    fig.savefig(path, dpi=100, bbox_inches="tight")
    plt.close(fig)


def plot_equal_time(results, path, r_show=40):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    cmap = plt.get_cmap("coolwarm")
    rhos = [r[0]["rho"] for r in results]
    for res, st, ci, _ in results:
        if ci is None:
            continue
        c = cmap((res["rho"] - min(rhos)) / (max(rhos) - min(rhos)))
        rr = np.arange(1, min(r_show, res["N"] // 2) + 1)
        null = -1 / (res["N"] - 1)
        for a in ax:
            a.plot(rr, st["C_eq"][rr] - null, color=c, lw=1.2, label=f"{res['rho']:.2f}")
            a.fill_between(rr, ci["C_eq"][0][rr] - null, ci["C_eq"][1][rr] - null, color=c, alpha=0.2)
    ax[0].axhline(0, color="k", lw=0.6)
    ax[0].set_ylabel("C(r) − (−1/(N−1))  [excess over shuffle]")
    ax[1].set_yscale("symlog", linthresh=1e-3)
    for a in ax:
        a.set_xlabel("distance r [cars]")
    ax[0].set_title("Equal-time velocity correlation (95% run bootstrap)")
    ax[1].set_title("same, symlog")
    ax[0].legend(title="rho", fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def plot_lag_maps(results, args, path):
    n = len(results)
    vmax = max(np.abs(st["C_map"][:, np.arange(st["C_map"].shape[1]) != args.r_max]).max()
               for _, st, ci, _ in results if ci is not None)
    fig, axes = plt.subplots(1, n, figsize=(2.3 * n, 4.6), sharey=True, squeeze=False)
    for ax, (res, st, ci, rb) in zip(axes[0], results):
        ax.set_title(f"rho={res['rho']:.2f}" + ("\nback ridge" if rb and rb["detected"] else ""),
                     fontsize=9)
        if ci is None:
            continue
        C = st["C_map"].copy()
        C[:, args.r_max] = np.nan  # 同じ車の持続は伝播に数えない
        im = ax.imshow(C, origin="upper", aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax,
                       extent=[-args.r_max - 0.5, args.r_max + 0.5, args.tau_max + 0.5, -0.5])
        ks = np.arange(1, args.r_max + 1)
        res_mask = rb["resolved"]
        ax.plot(-ks[res_mask], rb["tau_star"][res_mask], "k.", ms=5)
        ax.plot(-ks[~res_mask], rb["tau_star"][~res_mask], "x", color="gray", ms=4)
        ax.set_xlabel("r [cars] (− = behind)")
    axes[0, 0].set_ylabel("lag tau [step]")
    fig.colorbar(im, ax=axes, label="C(r, tau)  (r=0 masked)", shrink=0.8)
    fig.suptitle("Lagged correlation. dots: resolved backward peak tau*_k, x: not resolved")
    fig.savefig(path, dpi=100, bbox_inches="tight")
    plt.close(fig)


def plot_density_summary(results, ms, path):
    ok = [r for r in results if r[2] is not None]
    rho = np.array([r[0]["rho"] for r in ok])
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))

    def err(ax, key, label, color, diff=False):
        if diff:
            pts = [(r[0]["rho"], r[0]["diff_vs_free"][key]) for r in ok if "diff_vs_free" in r[0]]
            x = np.array([p[0] for p in pts])
            y = np.array([p[1]["est"] for p in pts])
            lo = np.array([p[1]["ci"][0] for p in pts])
            hi = np.array([p[1]["ci"][1] for p in pts])
        else:
            x = rho
            y = np.array([r[0][key] for r in ok])
            lo = np.array([r[0][key + "_ci"][0] for r in ok])
            hi = np.array([r[0][key + "_ci"][1] for r in ok])
        ax.errorbar(x, y, yerr=[y - lo, hi - y], fmt="o-", color=color, ms=4, capsize=2, label=label)

    def shade(ax):
        ax.axvspan(min(CANDIDATES) - 0.005, max(CANDIDATES) + 0.005, color="0.9", zorder=0)

    ax = axes[0, 0]
    ax.plot(rho, [r[0]["flow"] for r in ok], "ko-", ms=4)
    ax.set_ylabel("flow J")
    ax.set_title("Fundamental diagram (shaded: candidate band, fixed a priori)")
    for m, c in zip(ms, ("tab:green", "tab:blue", "tab:purple")):
        err(axes[0, 1], f"B{m}", f"m={m}", c)
    axes[0, 1].axhline(1, color="k", lw=0.6)
    axes[0, 1].set_title("Block variance ratio B_m (1 = as random m cars)")
    err(axes[0, 2], "L_back", "L_back = mean_k max_{tau>=1} C(-k,tau)", "tab:red")
    err(axes[0, 2], "excess_back", "excess over equal-time C(-k,0)", "tab:orange")
    err(axes[0, 2], "asym", "backward − forward", "tab:brown")
    axes[0, 2].axhline(0, color="k", lw=0.6)
    axes[0, 2].set_title("Lagged coupling, k = 1..r_max")
    err(axes[1, 0], "B8", "B8 − B8(free)", "tab:blue", diff=True)
    err(axes[1, 0], "L_back", "L_back − L_back(free)", "tab:red", diff=True)
    axes[1, 0].axhline(0, color="k", lw=0.6)
    axes[1, 0].set_title(f"Difference vs free flow rho={FREE} (95% run bootstrap)")

    ax = axes[1, 1]
    cmap = plt.get_cmap("coolwarm")
    for r in ok:
        c = cmap((r[0]["rho"] - rho.min()) / (rho.max() - rho.min()))
        P = np.array(r[0]["back"]["P_back"])
        ax.plot(np.arange(1, len(P) + 1), P, "o-", color=c, ms=3, label=f"{r[0]['rho']:.2f}")
    ax.set_xlabel("k [cars behind]")
    ax.set_ylabel("max_{tau>=1} C(-k, tau)")
    ax.set_title("Backward lagged peak by distance")
    ax.legend(fontsize=6, ncol=2, title="rho")

    ax = axes[1, 2]
    for r in ok:
        c = cmap((r[0]["rho"] - rho.min()) / (rho.max() - rho.min()))
        rb = r[0]["ridge_back"]
        ts = np.array(rb["tau_star"], dtype=float)
        ts[~np.array(rb["resolved"])] = np.nan
        ax.plot(np.arange(1, len(ts) + 1), ts, "o-", color=c, ms=3)
    ax.set_xlabel("k [cars behind]")
    ax.set_ylabel("tau*_k [step] (resolved only)")
    ax.set_title("Delay of backward peak")
    for ax in (axes[0, 0], axes[0, 1], axes[0, 2], axes[1, 0]):
        shade(ax)
        ax.set_xlabel("density rho")
        ax.legend(fontsize=7) if ax.get_legend_handles_labels()[0] else None
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


# ---------------------------------------------------------------------------- 出力
def to_jsonable(x):
    if isinstance(x, dict):
        return {k: to_jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [to_jsonable(v) for v in x]
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    return x


def write_outputs(results, args, outdir):
    rows = [r[0] for r in results]
    with open(os.path.join(outdir, "summary.json"), "w") as f:
        json.dump(to_jsonable({"config": vars(args), "results": rows}), f, indent=1, ensure_ascii=False)
    cols = ["rho", "role", "N", "runs", "flow", "var", "B4", "B8", "B16", "L_back", "excess_back",
            "asym", "null95", "K_ridge_back", "ridge_back", "K_ridge_fwd", "xi", "verdict",
            "dB8", "dB8_lo", "dB8_hi", "dL", "dL_lo", "dL_hi", "branch_ok", "drift_ok"]
    with open(os.path.join(outdir, "summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in rows:
            d = r.get("diff_vs_free", {})
            dec = r.get("decay")
            w.writerow([r["rho"], r["role"], r["N"], r["runs"], f"{r['flow']:.4f}", f"{r['var']:.4f}",
                        *(f"{r[k]:.4f}" if k in r else "" for k in ("B4", "B8", "B16", "L_back",
                                                                     "excess_back", "asym")),
                        f"{r['null95']:.4f}",
                        r.get("ridge_back", {}).get("K_ridge", ""), r.get("ridge_back", {}).get("detected", ""),
                        r.get("ridge_fwd", {}).get("K_ridge", ""),
                        f"{dec['xi']:.2f}" if dec else "", r.get("verdict", ""),
                        *(f"{v:.4f}" for k in ("B8", "L_back") if k in d
                          for v in (d[k]["est"], *d[k]["ci"])),
                        *([""] * (6 if not d else 0)),
                        r["check"].get("branch_ok", ""), r["check"]["drift_ok"]])


def print_table(results):
    print("\n rho   role       J      B8 [95%]              L_back [95%]          K_back ridge  "
          "B8−free [95%]           L_back−free [95%]        verdict")
    for res, *_ in results:
        if not res["defined"]:
            print(f" {res['rho']:.2f}  {res['role']:<9}  undefined (zero velocity variance)")
            continue
        line = (f" {res['rho']:.2f}  {res['role']:<9} {res['flow']:.3f}  "
                f"{res['B8']:.3f} [{res['B8_ci'][0]:.3f},{res['B8_ci'][1]:.3f}]  "
                f"{res['L_back']:+.4f} [{res['L_back_ci'][0]:+.4f},{res['L_back_ci'][1]:+.4f}]  "
                f"{res['ridge_back']['K_ridge']:>2}  {str(res['ridge_back']['detected']):<5}  ")
        d = res.get("diff_vs_free")
        if d:
            line += (f"{d['B8']['est']:+.3f} [{d['B8']['ci'][0]:+.3f},{d['B8']['ci'][1]:+.3f}]  "
                     f"{d['L_back']['est']:+.4f} [{d['L_back']['ci'][0]:+.4f},{d['L_back']['ci'][1]:+.4f}]  "
                     f"{res['verdict']}")
        print(line)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--L", type=int, default=1000)
    ap.add_argument("--vmax", type=int, default=5)
    ap.add_argument("--p", type=float, default=0.1)
    ap.add_argument("--densities", type=float, nargs="+", default=[FREE, *CANDIDATES, *JAMMED])
    ap.add_argument("--runs", type=int, default=32, help="密度ごとの独立ラン数（半数ずつ jam / homog 初期）")
    ap.add_argument("--burn", type=int, default=10000)
    ap.add_argument("--steps", type=int, default=4096)
    ap.add_argument("--tau-max", type=int, default=32)
    ap.add_argument("--r-max", type=int, default=8)
    ap.add_argument("--k-min", type=int, default=3, help="尾根と判定する連続 k の最小数")
    ap.add_argument("--ms", type=int, nargs="+", default=[4, 8, 16])
    ap.add_argument("--n-perm", type=int, default=100)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quick", action="store_true", help="少ないラン・短い記録で動作確認")
    ap.add_argument("--outdir", default=None)
    args = ap.parse_args()
    if args.quick:
        args.runs, args.burn, args.steps, args.n_perm, args.n_boot = 8, 3000, 1024, 20, 200
    if args.runs % 2:
        ap.error("--runs must be even")
    if 8 not in args.ms:
        ap.error("--ms must include 8 (main block size)")
    if not any(np.isclose(r, FREE) for r in args.densities):
        ap.error(f"--densities must include the free-flow reference {FREE}")
    args.densities = sorted(args.densities)
    args.outdir = args.outdir or os.path.join(here, "out", "p1_coupling_quick" if args.quick else "p1_coupling")
    os.makedirs(args.outdir, exist_ok=True)

    rng_ana = np.random.default_rng([args.seed, 1])
    all_sums = []
    for rho in args.densities:
        rng_sim = np.random.default_rng([args.seed, 0, int(round(rho * 10000))])
        all_sums.append(run_density(rho, args, rng_sim, rng_ana))

    results = analyse(all_sums, args, rng_ana)
    print_table(results)
    plot_relaxation(all_sums, args, os.path.join(args.outdir, "relaxation.png"))
    plot_spacetime(all_sums, args, os.path.join(args.outdir, "carorder_spacetime.png"))
    plot_equal_time(results, os.path.join(args.outdir, "equal_time_corr.png"))
    plot_lag_maps(results, args, os.path.join(args.outdir, "lag_maps.png"))
    plot_density_summary(results, args.ms, os.path.join(args.outdir, "density_summary.png"))
    write_outputs(results, args, args.outdir)
    print(f"\nsaved figures and summary to {args.outdir}")


if __name__ == "__main__":
    main()
