"""Run the bootstrap on simulated data, then PBMC 3k, and save results.json and the figure."""
import json, os, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from bootstrap import METHODS, simulate, factor, bootstrap_m
from pbmc import load

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results.json")
RUNS = [("simulated", 3, {m: 1000 for m in METHODS}),
        ("pbmc3k", 10, {"PCA": 1000, "NMF": 200, "LDA": 10, "DictionaryLearning": 10})]


def summary(raw, matched, scale, seconds):
    s = lambda x: {"mean": float(x.mean()), "sd": float(x.std(ddof=1))}
    return {"n_boot": len(raw), "M": s(matched), "M_unmatched": s(raw),
            "M_relative": s(matched / scale), "seconds": round(seconds, 1),
            "values": matched.round(6).tolist()}


def main():
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    for name, t, boots in RUNS:
        A = simulate(n=100, seed=1) if name == "simulated" else load()
        for method in METHODS:
            if method in res.get(name, {}):
                continue
            start = time.time()
            B, C = factor(method, A, t)
            raw, matched = bootstrap_m(method, A, t, boots[method])
            scale = np.sum(B ** 2) + np.sum(C ** 2)
            res.setdefault(name, {})[method] = summary(raw, matched, scale, time.time() - start)
            json.dump(res, open(OUT, "w"), indent=1)
            print(name, method, res[name][method]["M"], flush=True)
    figure(res)


def figure(res):
    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    for row, name in zip(axes, ["simulated", "pbmc3k"]):
        for ax, method in zip(row, METHODS):
            r = res[name][method]
            ax.hist(r["values"], bins=30, color="#3b6ea5")
            ax.set_title(f"{name}, {method}\nmean {r['M']['mean']:.3g}, SD {r['M']['sd']:.3g}, B = {r['n_boot']}", fontsize=9)
            ax.set_xlabel("M")
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "histograms.png"), dpi=110)


if __name__ == "__main__":
    main()
