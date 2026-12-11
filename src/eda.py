"""Exploratory data analysis: class balance, example images, class-mean images, feature embedding.

Usage:  python -m src.eda
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from . import style
from .common import CLASS_NAMES, RESULTS, SPLITS, load_split, write_json
from .features import get_features


def class_balance():
    rows = []
    for s in SPLITS:
        _, y = load_split(s, 64)
        rows.append({"split": s, "n": len(y), "normal": int((y == 0).sum()), "pneumonia": int((y == 1).sum()),
                     "pneumonia_frac": float(y.mean())})
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "class_balance.csv", index=False)
    return df


def fig_dataset():
    """Fig: three random training images per class, the class-mean image, and the mean difference."""
    from matplotlib.colors import LinearSegmentedColormap

    imgs, y = load_split("train", 128)
    rng = np.random.default_rng(3)
    fig = plt.figure(figsize=(style.COL_W, 1.5))
    gs = fig.add_gridspec(2, 5, wspace=0.05, hspace=0.06, width_ratios=[1, 1, 1, 1, 1.75])
    means = {}
    for r, cls in enumerate((0, 1)):
        means[cls] = imgs[y == cls].mean(0)
        picks = rng.choice(np.where(y == cls)[0], 3, replace=False)
        for c in range(4):
            ax = fig.add_subplot(gs[r, c])
            ax.imshow(imgs[picks[c]] if c < 3 else means[cls], cmap="gray", vmin=0, vmax=255)
            ax.set_xticks([]), ax.set_yticks([]), ax.grid(False)
            for sp in ax.spines.values():
                sp.set_visible(False)
            if c == 0:
                ax.set_ylabel(CLASS_NAMES[cls], fontsize=7)
            if r == 0:
                ax.set_title("class mean" if c == 3 else "", fontsize=6.3, color=style.TEXT_2)
    d = means[1] - means[0]
    lim = np.abs(d).max()
    div = LinearSegmentedColormap.from_list("div", ["#1757ac", "#84b9f3", "#efefef", "#f4a3a3", "#b8292a"])
    ax = fig.add_subplot(gs[:, 4])
    h = ax.imshow(d, cmap=div, vmin=-lim, vmax=lim)
    ax.set_xticks([]), ax.set_yticks([]), ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title("mean difference\n(pneu. \u2212 normal)", fontsize=6.0, color=style.TEXT_2)
    cb = fig.colorbar(h, ax=ax, orientation="horizontal", fraction=0.07, pad=0.03, aspect=14)
    cb.ax.tick_params(labelsize=5.2, length=1.5)
    cb.outline.set_visible(False)
    style.save(fig, "fig_dataset")


def fig_pipeline():
    """Fig: schematic of the experimental pipeline."""
    from matplotlib.patches import FancyBboxPatch

    fig, ax = plt.subplots(figsize=(style.COL_W, 1.85))
    ax.set_xlim(0, 100), ax.set_ylim(-1, 57)
    ax.axis("off")

    def box(x, y, w, h, text, fc, ec, bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.6", fc=fc, ec=ec, lw=0.8))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=5.2, color=style.TEXT,
                fontweight="bold" if bold else "normal", linespacing=1.15)

    def arrow(x0, y0, x1, y1):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="-|>", lw=0.7, color=style.TEXT_2, shrinkA=0, shrinkB=0,
                                    mutation_scale=6))

    blue_fc, blue_ec = "#e8f2fe", style.SLOTS[0]
    org_fc, org_ec = "#fdebe1", style.SLOTS[1]
    grey_fc, grey_ec = "#f4f4f4", style.TEXT_2
    box(0.5, 20, 11, 16, "5,856\nCXRs", grey_fc, grey_ec, True)
    box(15, 38, 26, 14, "Features: pixels\n+PCA, HOG, LBP,\nHOG+LBP", blue_fc, blue_ec)
    box(45, 38, 25.5, 14, "LR, SVM, RF,\nXGBoost\n(5-fold CV)", blue_fc, blue_ec)
    box(15, 4, 26, 14, "Augmentation,\nclass-weighted\nBCE loss", org_fc, org_ec)
    box(45, 4, 25.5, 14, "Small CNN,\nResNet-18:\nscratch, ImageNet", org_fc, org_ec)
    box(74, 20, 25.5, 16, "Val-selected\nthreshold; test\nAUC, sens., spec.", grey_fc, grey_ec)
    box(74, 41, 25.5, 11, "Dataset-shift\nanalysis", grey_fc, grey_ec)
    box(74, 4, 25.5, 11, "Grad-CAM,\nlabel-shift EM", grey_fc, grey_ec)
    arrow(12, 31, 14.5, 44); arrow(12, 25, 14.5, 11)
    arrow(41.5, 45, 44.5, 45); arrow(41.5, 11, 44.5, 11)
    arrow(71, 45, 73.5, 31); arrow(71, 11, 73.5, 25)
    arrow(86.75, 36.5, 86.75, 40.5); arrow(86.75, 19.5, 86.75, 15.5)
    ax.text(42.75, 54.6, "classical pipeline", ha="center", fontsize=5.6, color=style.TEXT, fontweight="bold")
    ax.text(42.75, 0.0, "deep pipeline", ha="center", fontsize=5.6, color=style.TEXT, fontweight="bold")
    style.save(fig, "fig_pipeline")


def fig_embedding():
    """Fig: 2-D t-SNE of HOG descriptors (train subsample + test) coloured by class, marked by split."""
    Xtr, ytr = get_features("hog", "train")
    Xte, yte = get_features("hog", "test")
    rng = np.random.default_rng(0)
    i = rng.choice(len(ytr), 1500, replace=False)
    X = np.vstack([Xtr[i], Xte])
    y = np.concatenate([ytr[i], yte])
    split = np.array(["train"] * len(i) + ["test"] * len(yte))
    Z = PCA(50, random_state=0).fit_transform(X)
    E = TSNE(2, perplexity=30, init="pca", random_state=0).fit_transform(Z)
    fig, axes = plt.subplots(1, 2, figsize=(style.COL_W, 1.6), sharex=True, sharey=True)
    for cls in (0, 1):
        m = y == cls
        axes[0].scatter(E[m, 0], E[m, 1], s=3, lw=0, alpha=0.6, color=style.CLASS_COLORS[CLASS_NAMES[cls]],
                        label=CLASS_NAMES[cls])
    for s, mk in (("train", "o"), ("test", "^")):
        m = split == s
        axes[1].scatter(E[m, 0], E[m, 1], s=3 if s == "train" else 4, lw=0, alpha=0.6, marker=mk,
                        color=style.SPLIT_COLORS[s], label=s)
    for ax in axes:
        ax.set_xticks([]), ax.set_yticks([])
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 0.98), ncol=2, markerscale=3, handletextpad=0.1,
                  columnspacing=0.8, fontsize=6.3)
        ax.set_xlabel("t-SNE 1")
    axes[0].set_ylabel("t-SNE 2")
    style.save(fig, "fig_tsne_hog")


def main():
    style.apply()
    df = class_balance()
    print(df.to_string(index=False))
    imgs, _ = load_split("train", 64)
    write_json({"image_shape": list(imgs.shape[1:]), "pixel_mean": float(imgs.mean()), "pixel_std": float(imgs.std())},
               RESULTS / "dataset_stats.json")
    fig_dataset()
    fig_pipeline()
    fig_embedding()


if __name__ == "__main__":
    main()
