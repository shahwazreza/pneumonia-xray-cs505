"""Dataset-shift analysis via adversarial validation.

A classifier is trained to tell images of split A from images of split B. If the splits
come from the same distribution its cross-validated ROC-AUC is ~0.5; larger values mean
the splits are distinguishable (covariate shift). Running it within each class separates
covariate shift from the change in class prevalence (label shift).

Usage:  python -m src.shift
"""
from __future__ import annotations

import warnings

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import ks_2samp
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import style
from .common import RESULTS, load_split, write_json
from .features import get_features

warnings.filterwarnings("ignore", category=FutureWarning)


def adversarial_auc(Xa, Xb, seed=0):
    X = np.vstack([Xa, Xb])
    y = np.r_[np.zeros(len(Xa)), np.ones(len(Xb))]
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=5000))
    s = cross_val_score(clf, X, y, scoring="roc_auc", cv=StratifiedKFold(5, shuffle=True, random_state=seed), n_jobs=-1)
    return float(s.mean()), float(s.std())


def intensity_stats(imgs):
    f = imgs.reshape(len(imgs), -1).astype(np.float32)
    return f.mean(1), f.std(1)


def main():
    style.apply()
    H = {s: get_features("hog", s) for s in ("train", "val", "test")}
    out = {"adversarial_auc": {}, "intensity": {}}
    comparisons = [
        ("train vs val (control)", "train", "val", None),
        ("train vs test", "train", "test", None),
        ("train vs test | normal", "train", "test", 0),
        ("train vs test | pneumonia", "train", "test", 1),
    ]
    for label, a, b, cls in comparisons:
        (Xa, ya), (Xb, yb) = H[a], H[b]
        if cls is not None:
            Xa, Xb = Xa[ya == cls], Xb[yb == cls]
        m, sd = adversarial_auc(Xa, Xb)
        out["adversarial_auc"][label] = {"mean": m, "std": sd, "n_a": len(Xa), "n_b": len(Xb)}
        print(f"{label:28s} AUC = {m:.3f} +- {sd:.3f}  (n={len(Xa)} vs {len(Xb)})")

    stats = {s: intensity_stats(load_split(s, 64)[0]) for s in ("train", "val", "test")}
    for name, k in (("mean_intensity", 0), ("contrast_std", 1)):
        out["intensity"][name] = {s: {"mean": float(stats[s][k].mean()), "std": float(stats[s][k].std())}
                                  for s in stats}
        for b in ("val", "test"):
            ks = ks_2samp(stats["train"][k], stats[b][k])
            out["intensity"][name][f"ks_train_vs_{b}"] = {"D": float(ks.statistic), "p": float(ks.pvalue)}
    write_json(out, RESULTS / "shift.json")

    # Figure: adversarial AUC per comparison + per-image mean-intensity distributions.
    fig, axes = plt.subplots(1, 2, figsize=(style.COL_W, 1.6), gridspec_kw={"width_ratios": [1.25, 1]})
    labels = list(out["adversarial_auc"])
    vals = [out["adversarial_auc"][k]["mean"] for k in labels]
    errs = [out["adversarial_auc"][k]["std"] for k in labels]
    yy = np.arange(len(labels))[::-1]
    ax = axes[0]
    ax.barh(yy, np.array(vals) - 0.5, left=0.5, height=0.55, color=style.SLOTS[0], xerr=errs,
            error_kw=dict(lw=0.7, capsize=1.5, ecolor=style.TEXT_2))
    for y_, v, e in zip(yy, vals, errs):
        ax.text(max(v, 0.5) + e + 0.015, y_, f"{v:.2f}", va="center", fontsize=6.3)
    ax.axvline(0.5, color=style.TEXT_2, lw=0.7, ls="--")
    ax.set_yticks(yy, [k.replace(" (control)", "\n(control)").replace(" | ", "\n| ") for k in labels], fontsize=5.8)
    ax.set_xlim(0.45, 1.05)
    ax.set_xlabel("Split-discrimination AUC")
    ax.grid(axis="y", visible=False)
    ax = axes[1]
    bins = np.linspace(40, 220, 40)
    for s, ls in (("train", "-"), ("test", "--")):
        h, e = np.histogram(stats[s][0], bins=bins, density=True)
        ax.plot((e[1:] + e[:-1]) / 2, h, color=style.SPLIT_COLORS[s], ls=ls, label=s)
    ax.set_xlabel("Per-image mean intensity")
    ax.set_ylabel("Density")
    ax.set_yticks([])
    ax.legend(loc="upper left")
    fig.tight_layout(w_pad=0.6)
    style.save(fig, "fig_shift")


if __name__ == "__main__":
    main()
