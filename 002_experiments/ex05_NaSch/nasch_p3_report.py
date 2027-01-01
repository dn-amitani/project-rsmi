"""Run-paired summaries and figures for the P3 car-coordinate experiment."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


WIDTHS = (2, 4, 8)
TARGETS = {1: 1, 4: 5, 8: 10}
METHODS = {"multi": "o", "direct": "s", "rear": "^"}


def _csv(path, records):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def _density(rows, rng):
    """Return seed means and paired bootstrap replicates for every score."""
    runs = sorted({(r["branch"], r["run"]) for r in rows})
    seeds = sorted({r["seed"] for r in rows})
    keys = sorted({(r["order"], r["method"], r["width"], r["distance"]) for r in rows})
    ri, si, ki = ({v: i for i, v in enumerate(seq)} for seq in (runs, seeds, keys))
    scores = np.full((len(runs), len(seeds), len(keys), 2), np.nan)
    for r in rows:
        k = (r["order"], r["method"], r["width"], r["distance"])
        cell = scores[ri[r["branch"], r["run"]], si[r["seed"]], ki[k]]
        if not np.isnan(cell).all():
            raise ValueError(f"Duplicate test score: {r}")
        cell[:] = r["gain"], r["nce"]
    if not np.isfinite(scores).all():
        raise ValueError("Expected finite scores for every paired run, seed and condition")

    # Multiplicities of sampled runs, shared across seeds, orders, and all scores.
    weights = np.zeros((2000, len(runs)))
    for branch in sorted({b for b, _ in runs}):
        idx = [i for i, (b, _) in enumerate(runs) if b == branch]
        n = len(idx)
        weights[:, idx] = rng.multinomial(n, np.full(n, 1 / n), size=len(weights))
    weights /= len(runs)
    seed_means = scores.mean(axis=0)
    boot = (weights @ scores.mean(axis=1).reshape(len(runs), -1)).reshape(-1, len(keys), 2)
    # Linear contrasts can now subtract the same entries (seeds and draws).
    return seeds, {(*key, metric): np.r_[seed_means[:, i, m], boot[:, i, m]]
                   for i, key in enumerate(keys) for m, metric in enumerate(("gain", "nce"))}


def report(out: Path, rows: list[dict], images: dict):
    """Write detailed test scores, seed results, 95% run intervals, and P3 figures."""
    out.mkdir(parents=True, exist_ok=True)
    rhos = sorted({r["rho"] for r in rows})
    if len(rhos) != 2:
        raise ValueError("P3 compares two densities")
    _csv(out / "p3_runs.csv", rows)
    summaries, by_seed, curves, changes = [], [], {}, {}
    rng = np.random.default_rng(5303)

    def record(kind, rho, reference, key, ref_width, values, seeds):
        order, method, width, distance, metric = key
        fields = dict(comparison=kind, rho=rho, reference_rho=reference, order=order,
                      method=method, width=width, reference_width=ref_width,
                      distance=distance, lag=TARGETS[distance], metric=metric)
        points, draws = values[:len(seeds)], values[len(seeds):]
        mean = points.mean()
        lo, hi = np.percentile(draws, [2.5, 97.5])
        summaries.append(dict(**fields, mean=mean, lo95=lo, hi95=hi))
        by_seed.extend(dict(**fields, seed=s, mean=x) for s, x in zip(seeds, points))
        if kind == "score":
            curves[(rho, *key)] = (mean, lo, hi)

    for rho in rhos:
        seeds, scores = _density([r for r in rows if r["rho"] == rho], rng)
        for key, value in scores.items():
            order, method, width, distance, metric = key
            record("score", rho, "", key, "", value, seeds)
            if order == "real":
                ctrl = scores.get(("shuffled", method, width, distance, metric))
                if ctrl is not None:
                    record("real-shuffled", rho, "", key, "", value - ctrl, seeds)
            if metric == "nce" and method != "rear":
                ref = "rear" if method == "multi" else "multi"
                record(f"{method}-{ref}", rho, "", key, "",
                       value - scores[order, ref, width, distance, metric], seeds)
            if metric == "gain":
                for ref_width in WIDTHS:
                    if ref_width >= width:
                        continue
                    delta = value - scores[order, method, ref_width, distance, metric]
                    record("width_difference", rho, "", key, ref_width, delta, seeds)
                    if width == 8 and ref_width == 2:
                        changes[rho, key] = (seeds, delta)

    low, high = rhos
    for (rho, key), (seeds, delta) in changes.items():
        if rho == high:
            low_seeds, low_delta = changes[low, key]
            if low_seeds != seeds:
                raise ValueError("Seed-level density contrasts require matching training seed IDs")
            record("density_difference_of_width_differences", high, low, key, 2,
                   delta - low_delta, seeds)
    _csv(out / "p3_intervals.csv", summaries)
    _csv(out / "p3_seeds.csv", by_seed)
    _figures(out, images, curves, rhos)


def _line(ax, curves, rho, order, method, distance, metric, color, style="-", label=None):
    mean, lo, hi = np.array([curves[rho, order, method, w, distance, metric]
                             for w in WIDTHS]).T
    ax.plot(WIDTHS, mean, style, marker=METHODS[method], color=color, label=label)
    ax.fill_between(WIDTHS, lo, hi, color=color, alpha=.12)
    ax.set_xticks(WIDTHS)


def _figures(out, images, curves, rhos):
    fig, axes = plt.subplots(2, 5, figsize=(15, 6), layout="constrained",
                             gridspec_kw={"width_ratios": [1, 1, 1, 1, 1.5]})
    cmap = plt.get_cmap("viridis").with_extremes(bad="lightgray")
    for i, rho in enumerate(rhos):
        for j, (ax, width) in enumerate(zip(axes[i, :4], (1, *WIDTHS))):
            image = ax.imshow(images[rho][j], origin="upper", aspect="auto",
                              interpolation="nearest", cmap=cmap, vmin=0, vmax=5)
            if not i:
                ax.set_title("Raw speed" if width == 1 else f"{width}-car label")
            if not j:
                ax.set_ylabel(f"$\\rho={rho}$\ntime step")
            if i:
                ax.set_xlabel("car index")
        ax = axes[i, 4]
        ax.axhline(0, color=".7", lw=.8)
        for j, method in enumerate(METHODS):
            _line(ax, curves, rho, "real", method, 8, "gain", f"C{j}", label=method)
        ax.set(xlabel="input width (cars)", ylabel="$G_w$ (nats)")
        if not i:
            ax.set_title("Real order: 8 cars back, +10 steps")
            ax.legend()
    fig.colorbar(image, ax=axes[:, :4].ravel().tolist(), location="bottom",
                 shrink=.55, label="Speed (labels: training mean; gray: missing)")
    fig.savefig(out / "p3_snapshots.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(4, 3, figsize=(13, 10), layout="constrained", sharex=True)
    for i, (metric, order) in enumerate((m, o) for m in ("gain", "nce")
                                        for o in ("real", "shuffled")):
        for ax, (distance, lag) in zip(axes[i], TARGETS.items()):
            ax.axhline(0, color=".7", lw=.8)
            for k, rho in enumerate(rhos):
                for j, method in enumerate(METHODS):
                    _line(ax, curves, rho, order, method, distance, metric, f"C{j}",
                          ("-", "--")[k], f"{method}, ρ={rho}")
            if not i:
                ax.set_title(f"{distance} car(s) back, +{lag} step(s)")
            if i == 3:
                ax.set_xlabel("input width (cars)")
        axes[i, 0].set_ylabel(f"{order}\n" + ("$G_w$" if metric == "gain" else "InfoNCE") + " (nats)")
    axes[0, -1].legend(fontsize="small", loc="upper left", bbox_to_anchor=(1, 1))
    fig.savefig(out / "p3_scores.png", dpi=150)
    plt.close(fig)
