"""Summarize P4 scores with paired, branch-stratified run resampling."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from nasch_p3_report import _csv
from nasch_p4_data import CASES, OUT, case_name


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def interval(values, weights):
    means = values.mean(1)
    draws = weights @ values.mean(0)
    lo, hi = np.percentile(draws, (2.5, 97.5))
    return dict(mean=means.mean(), lo95=lo, hi95=hi,
                **{f"s{s}": x for s,x in zip((5401,5402,5403),means)})


def summarize(dest, meta, density_draws=None):
    rows = read(dest / "scores.csv")
    seeds = sorted({int(r["seed"]) for r in rows})
    runs = sorted({int(r["run"]) for r in rows})
    assert len(seeds) == 3
    tables = {}
    for r in rows:
        key = (r["objective"], int(r["width"]), r["order"], r["method"])
        if key not in tables:
            tables[key] = np.full((3, len(runs)), np.nan)
        tables[key][seeds.index(int(r["seed"])), runs.index(int(r["run"]))] = float(r["nce"])
    for key, data in list(tables.items()):
        obj, w, order, method = key
        if order == "real" and method == "multi":
            for ref in ("rear", "mean", "direct"):
                if (obj,w,order,ref) in tables:
                    tables[obj,w,order,"multi-"+ref] = data-tables[obj,w,order,ref]
            tables[obj,w,order,"real-shuffled"] = data-tables[obj,w,"shuffled",method]
            if w > 8:
                tables[obj,w,order,"multi-width8"] = data-tables[obj,8,order,method]
    flow = np.array(meta["flow"])[runs]
    tables["flow",8,"real","flow"] = np.tile(flow, (3,1))
    rng = np.random.default_rng(meta["sim_seed"]+11)
    result = []
    for scope in ("all","jam"):
        idx, weights = [], []
        for b, p in meta["splits"].items():
            if scope != "all" and scope != b:
                continue
            ids = [runs.index(i) for i in p["test"]]
            idx.extend(ids)
            weights.append(rng.multinomial(len(ids), np.full(len(ids),1/len(ids)),size=2000))
        weights = np.column_stack(weights)/len(idx)
        for (obj,w,order,method), values in tables.items():
            if not np.isfinite(values).all():
                raise ValueError(f"Incomplete paired scores: {dest} {obj} {w} {order} {method}")
            result.append(dict(L=meta["length"], rho=meta["rho"], burn=meta["burn"], scope=scope,
                               objective=obj, width=w, order=order, method=method,
                               **interval(values[:,idx],weights)))
            if (density_draws is not None and meta["length"] == 1000 and
                    order == "real" and method in ("multi","flow")):
                density_draws[scope,obj,meta["rho"]] = weights @ values[:,idx].mean(0)
    return result


def field_summary(dest):
    groups = {}
    for r in read(dest / "fields.csv"):
        key = (int(r["width"]), r["objective"], r["method"])
        groups.setdefault(key, []).append([float(r[k]) for k in ("iou","union","raw_wave","wave")])
    result = []
    for (w,obj,m), values in groups.items():
        iou, union, raw, wave = np.asarray(values).T
        both = np.isfinite(raw) & np.isfinite(wave)
        result.append(dict(width=w, objective=obj, method=m, run_seed_cases=len(raw),
                           empty=int((union==0).sum()), iou=np.nanmean(iou) if np.any(union) else np.nan,
                           raw_detect=np.isfinite(raw).mean(), detect=np.isfinite(wave).mean(),
                           raw_only=(np.isfinite(raw)&~np.isfinite(wave)).sum(), both=both.sum(),
                           speed_difference=(wave[both]-raw[both]).mean() if both.any() else np.nan,
                           speed_mae=np.abs(wave[both]-raw[both]).mean() if both.any() else np.nan))
    return result


def curves(out, rows, scope):
    fig, axes = plt.subplots(2,2,figsize=(11,7),layout="constrained")
    for ax,obj in zip(axes[0], ("space","future")):
        for j,method in enumerate(("multi","mean","rear")):
            for order,style in (("real","-"),("shuffled",":")):
                data = [r for r in rows if (r["L"],r["scope"],r["objective"],r["method"],r["order"])
                        == (1000,scope,obj,method,order)]
                x = [r["rho"] for r in data]
                ax.plot(x,[r["mean"] for r in data], style, color=f"C{j}", label=f"{method} {order}")
                ax.fill_between(x,[r["lo95"] for r in data],[r["hi95"] for r in data],
                                color=f"C{j}",alpha=.1)
                for s in (5401,5402,5403):
                    ax.scatter(x,[r[f"s{s}"] for r in data],s=5,color=f"C{j}",alpha=.55)
        ax.set(title=obj, xlabel="density",ylabel="test InfoNCE (nats)")
    axes[0,0].legend(fontsize=7)
    flow = [r for r in rows if r["L"]==1000 and r["scope"]==scope and r["objective"]=="flow"]
    axes[1,0].plot([r["rho"] for r in flow],[r["mean"] for r in flow],"k.-")
    axes[1,0].set(xlabel="density",ylabel="test flow")
    for method in ("multi-mean","multi-rear","real-shuffled"):
        data = [r for r in rows if (r["L"],r["scope"],r["objective"],r["method"])
                == (1000,scope,"space",method)]
        x = [r["rho"] for r in data]
        line, = axes[1,1].plot(x,[r["mean"] for r in data],".-",label=method)
        axes[1,1].fill_between(x,[r["lo95"] for r in data],[r["hi95"] for r in data],
                               color=line.get_color(),alpha=.15)
    axes[1,1].axhline(0,color=".5",lw=.7)
    axes[1,1].set(xlabel="density",ylabel="paired difference (nats)")
    axes[1,1].legend(fontsize=8)
    fig.savefig(out / f"information_{scope}.png",dpi=135)
    plt.close(fig)


def panels(out, cases, width, deep):
    methods = ["multi","direct"] if deep else ["multi"]
    keys = ["raw",f"mean{width}",*[f"{obj}_{m}{width}" for m in methods for obj in ("space","future")]]
    fig, axes = plt.subplots(len(cases),len(keys),squeeze=False,figsize=(3*len(keys),1.65*len(cases)),
                             layout="constrained")
    prof, pa = plt.subplots(len(cases),2*len(methods),squeeze=False,layout="constrained",
                            figsize=(6*len(methods),1.75*len(cases)))
    for row,(dest, meta) in enumerate(cases):
        rho = meta["rho"]
        with np.load(dest / "snapshot.npz") as z:
            for ax,k in zip(axes[row],keys):
                image = ax.imshow(z[k],aspect="auto",interpolation="nearest",vmin=0,vmax=5,
                                  cmap=plt.get_cmap("viridis").with_extremes(bad=".8"))
                if row == 0:
                    ax.set_title(k)
        axes[row,0].set_ylabel(f"ρ={rho}\ntime step")
        for m,method in enumerate(methods):
            with np.load(dest / f"real_space_w{width}_s5401_{method}_profile.npz") as z:
                counts = z["counts"][:,5].sum(-1)
                sums = z["sums"][5].sum(1)
            for a in range(6):
                n = counts[:,a].sum()
                if n == 0:
                    continue
                avg = sums[a]/n
                pa[row,2*m].plot(avg[:width],label=f"{a}: {n}/{(counts[:,a]>0).sum()}")
                pa[row,2*m+1].plot(np.arange(-10,11),avg[width:width+21],color=pa[row,2*m].lines[-1].get_color())
            pa[row,2*m].legend(fontsize=5,ncol=2,title="label: windows/runs",title_fontsize=6)
            for ax in pa[row,2*m:2*m+2]:
                ax.set_ylim(-.1,5.1)
            if row == 0:
                pa[row,2*m].set_title(f"{method}: rear speed = 5")
                pa[row,2*m+1].set_title("Block mean trajectory")
            pa[-1,2*m].set_xlabel("car offset")
            pa[-1,2*m+1].set_xlabel("time offset")
        pa[row,0].set_ylabel(f"ρ={rho}\nspeed")
    for ax in axes[-1]:
        ax.set_xlabel("car index")
    fig.colorbar(image, ax=list(axes.flat), location="bottom", shrink=.5, aspect=50,
                 label="Speed (labels: training mean; gray: missing)")
    tag = f"L{cases[0][1]['length']}_w{width}"
    fig.savefig(out / f"fields_{tag}.png",dpi=135)
    prof.savefig(out / f"profiles_{tag}.png",dpi=135)
    plt.close(fig)
    plt.close(prof)


def depth_plot(out, cases, scores, fields):
    fig, axes = plt.subplots(len(cases),3,squeeze=False,figsize=(11,2.8*len(cases)),
                             layout="constrained")
    for (dest,meta), (ax,info,pos) in zip(cases, axes):
        rho = meta["rho"]
        with np.load(dest / "low_lengths.npz") as z:
            hist = z["hist"].sum(0)
        keep = hist > 0
        ax.loglog(np.flatnonzero(keep),hist[keep]/hist.sum(),".")
        ax.set(xlabel="contiguous slow cars",ylabel=f"ρ={rho}\nprobability per stretch")
        for method in ("mean","multi","direct"):
            s = [r for r in scores if (r["L"],r["rho"],r["scope"],r["objective"],r["order"],r["method"])
                 == (4000,rho,"all","space","real",method)]
            info.plot([r["width"] for r in s],[r["mean"] for r in s],".-",label=method)
            f = [r for r in fields if (r["L"],r["rho"],r["method"]) == (4000,rho,method)
                 and r["objective"] in ("both","space")]
            pos.plot([r["width"] for r in f],[r["iou"] for r in f],".-",label=method)
        info.set(xlabel="cars per block",ylabel="test InfoNCE (nats)",xticks=[8,16,32])
        pos.set(xlabel="cars per block",ylabel="slow-region IoU",xticks=[8,16,32])
    axes[0,1].legend(fontsize=8)
    fig.savefig(out / "depth.png",dpi=135)
    plt.close(fig)


def report(out):
    scores, fields, cases = [], [], []
    density_draws, profiles = {}, []
    for length, density in CASES:
        dest = out / case_name(length,density)
        meta = json.loads((dest / "runs.json").read_text())
        if not meta["check"]["drift_ok"]:
            dest = out / "extended" / dest.name
            if not dest.exists():
                continue
            meta = json.loads((dest / "runs.json").read_text())
            if not meta["check"]["drift_ok"]:
                continue
        cases.append((dest,meta))
        scores.extend(summarize(dest,meta,density_draws))
        fields.extend(dict(L=length,rho=density/100,**r) for r in field_summary(dest))
        for file in sorted(dest.glob("real_space_*_profile.npz")):
            _, _, w, s, method, _ = file.stem.split("_")
            with np.load(file) as z:
                counts, sums = z["counts"], z["sums"]
            n = counts.sum(0)
            nr = (counts>0).sum(0)
            for rear,a,band in zip(*np.nonzero(n)):
                key = (rear,a,band)
                grad,stop,pos,neg = sums[key][-4:]/n[key]
                profiles.append(dict(L=length,rho=meta["rho"],width=w[1:],seed=s[1:],method=method,
                                     rear=rear,label=a,rounded_mean=band,windows=n[key],runs=nr[key],
                                     gradient=grad,stopped_fraction=stop,positive=pos,negative=neg))
    _csv(out / "intervals.csv",scores)
    _csv(out / "field_summary.csv",fields)
    _csv(out / "matched_profiles.csv",profiles)
    differences = []
    for scope,obj in sorted({(s,o) for s,o,_ in density_draws}):
        densities = sorted(d for s,o,d in density_draws if (s,o)==(scope,obj))
        for low, high in zip(densities,densities[1:]):
            delta = density_draws[scope,obj,high] - density_draws[scope,obj,low]
            lo,hi = np.percentile(delta,[2.5,97.5])
            differences.append(dict(scope=scope,objective=obj,low_rho=low,high_rho=high,
                                    lo95=lo,hi95=hi))
    _csv(out / "adjacent_densities.csv",differences)
    for scope in ("all","jam"):
        curves(out,scores,scope)
    for length in (1000,4000):
        subset = [c for c in cases if c[1]["length"]==length]
        if subset:
            for w in ((8,) if length==1000 else (8,16,32)):
                panels(out,subset,w,length==4000)
            if length == 4000:
                depth_plot(out,subset,scores,fields)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir",type=Path,default=OUT)
    report(parser.parse_args().outdir)
