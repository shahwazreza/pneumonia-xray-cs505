"""Aggregate every saved prediction into tables, statistical tests and paper figures.

Protocol
--------
* Decision threshold: chosen on the validation split (Youden's J); the test split is
  never used for any choice.
* Deep models: mean +- SD over seeds; curves use the seed-averaged probability.
* "Best classical" is the classical model with the highest 5-fold CV AUC on train.
* Label-shift adaptation (Saerens et al., 2002): probabilities are Platt-calibrated on
  validation, the test prevalence is estimated by EM from *unlabelled* test predictions,
  and the posteriors are re-weighted to that prevalence before thresholding at 0.5.

Usage:  python -m src.evaluate
"""
from __future__ import annotations

import json
from glob import glob
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, roc_curve

from . import style
from .common import (PRED_DIR, RESULTS, binary_metrics, bootstrap_ci, expected_calibration_error, load_predictions,
                     mcnemar_test, paired_bootstrap_auc_diff, write_json, youden_threshold)

DEEP_MAIN = {"Small CNN": "small_cnn", "ResNet-18 (scratch)": "resnet18_scratch",
             "ResNet-18 (ImageNet)": "resnet18_imagenet"}
ABLATIONS = {"Reference: 64 px, aug., weighted loss": "resnet18_imagenet", "128 px input": "abl_imagenet_128px",
             "No augmentation": "abl_imagenet_noaug", "No class weighting": "abl_imagenet_noweight"}
CLF_ORDER = ["LR", "SVM", "RF", "XGB"]
FEAT_ORDER = ["pixels", "hog", "lbp", "hog+lbp"]
FEAT_LABEL = {"pixels": "Pixels+PCA", "hog": "HOG", "lbp": "LBP", "hog+lbp": "HOG+LBP"}


# ------------------------------------------------------------------- helpers
def seeds_of(config: str) -> list[str]:
    return sorted(Path(p).stem for p in glob(str(PRED_DIR / f"{config}_s*.npz")))


def seed_average(config: str) -> dict:
    ds = [load_predictions(n) for n in seeds_of(config)]
    return {"val_y": ds[0]["val_y"], "test_y": ds[0]["test_y"],
            "val_p": np.mean([d["val_p"] for d in ds], 0), "test_p": np.mean([d["test_p"] for d in ds], 0)}


def pool(configs: list[str]) -> dict:
    ds = [load_predictions(n) for c in configs for n in seeds_of(c)]
    return {"val_y": ds[0]["val_y"], "test_y": ds[0]["test_y"],
            "val_p": np.mean([d["val_p"] for d in ds], 0), "test_p": np.mean([d["test_p"] for d in ds], 0)}


def evaluate(d: dict) -> dict:
    thr = youden_threshold(d["val_y"], d["val_p"])
    v = binary_metrics(d["val_y"], d["val_p"], thr)
    t = binary_metrics(d["test_y"], d["test_p"], thr)
    t05 = binary_metrics(d["test_y"], d["test_p"], 0.5)
    v05 = binary_metrics(d["val_y"], d["val_p"], 0.5)
    return {"thr": thr, "val_auc": v["auc"], "val_acc": v["acc"], "val_acc@0.5": v05["acc"],
            "test_auc": t["auc"], "acc": t["acc"], "sens": t["sens"], "spec": t["spec"], "f1": t["f1"],
            "bal_acc": t["bal_acc"], "acc@0.5": t05["acc"], "sens@0.5": t05["sens"], "spec@0.5": t05["spec"],
            "ece": expected_calibration_error(d["test_y"], d["test_p"])}


def per_seed_table(config: str) -> pd.DataFrame:
    return pd.DataFrame([{"run": n, **evaluate(load_predictions(n))} for n in seeds_of(config)])


def fmt(df: pd.DataFrame, col: str, digits=3) -> str:
    if len(df) == 1:
        return f"{df[col].iloc[0]:.{digits}f}"
    return f"{df[col].mean():.{digits}f} ± {df[col].std(ddof=1):.{digits}f}"


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def label_shift_adapt(d: dict, iters: int = 200) -> dict:
    """Platt-calibrate on val, estimate test prior by EM (Saerens et al. 2002), re-weight posteriors."""
    platt = LogisticRegression(C=1e6, max_iter=1000).fit(_logit(d["val_p"])[:, None], d["val_y"])
    pv = platt.predict_proba(_logit(d["val_p"])[:, None])[:, 1]
    pt = platt.predict_proba(_logit(d["test_p"])[:, None])[:, 1]
    prior_src = float(d["val_y"].mean())
    prior = prior_src
    for _ in range(iters):
        w1, w0 = prior / prior_src, (1 - prior) / (1 - prior_src)
        adj = w1 * pt / (w1 * pt + w0 * (1 - pt))
        new = float(adj.mean())
        if abs(new - prior) < 1e-7:
            break
        prior = new
    w1, w0 = prior / prior_src, (1 - prior) / (1 - prior_src)
    adj = w1 * pt / (w1 * pt + w0 * (1 - pt))
    return {"val_p_cal": pv, "test_p_cal": pt, "test_p_adj": adj, "prior_src": prior_src, "prior_est": prior,
            "prior_true": float(d["test_y"].mean())}


# --------------------------------------------------------------------- tables
def classical_table():
    cv = pd.read_csv(RESULTS / "classical_cv.csv")
    rows = []
    for _, r in cv.iterrows():
        e = evaluate(load_predictions(r["model"]))
        rows.append({**r.to_dict(), **{f"t_{k}": v for k, v in e.items()}})
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "table_classical.csv", index=False)
    best = df.loc[df["cv_auc"].idxmax()]
    return df, best["model"]


def main_table(best_classical: str):
    entries = {"Best classical": None, **DEEP_MAIN, "Deep ensemble": None}
    rows, curves = [], {}
    for label, cfg in entries.items():
        if label == "Best classical":
            per = pd.DataFrame([evaluate(load_predictions(best_classical))])
            curves[label] = load_predictions(best_classical)
            desc = best_classical
        elif label == "Deep ensemble":
            curves[label] = pool(list(DEEP_MAIN.values()))
            per = pd.DataFrame([evaluate(curves[label])])
            desc = f"mean of {sum(len(seeds_of(c)) for c in DEEP_MAIN.values())} deep models"
        else:
            per = per_seed_table(cfg)
            curves[label] = seed_average(cfg)
            desc = f"{len(per)} seeds"
        rows.append({"Model": label, "detail": desc,
                     **{c: fmt(per, c) for c in ["val_auc", "test_auc", "acc", "sens", "spec", "f1", "acc@0.5", "ece"]},
                     **{f"_{c}": per[c].mean() for c in ["val_auc", "test_auc", "acc", "sens", "spec", "f1",
                                                         "acc@0.5", "val_acc", "bal_acc", "spec@0.5", "sens@0.5"]},
                     **{f"_sd_{c}": (per[c].std(ddof=1) if len(per) > 1 else float("nan"))
                        for c in ["val_auc", "test_auc", "acc", "sens", "spec", "f1", "acc@0.5", "ece"]},
                     "_ece": per["ece"].mean(), "_thr": per["thr"].mean()})
    return pd.DataFrame(rows), curves


def ablation_table():
    rows = []
    for label, cfg in ABLATIONS.items():
        per = per_seed_table(cfg)
        if per.empty:
            continue
        rows.append({"Setting": label, "seeds": len(per),
                     **{c: fmt(per, c) for c in ["val_auc", "test_auc", "acc", "sens", "spec", "acc@0.5"]},
                     **{f"_{c}": per[c].mean() for c in ["val_auc", "test_auc", "acc", "sens", "spec", "acc@0.5"]},
                     **{f"_sd_{c}": (per[c].std(ddof=1) if len(per) > 1 else float("nan"))
                        for c in ["val_auc", "test_auc", "acc", "sens", "spec", "acc@0.5"]}})
    return pd.DataFrame(rows)


def to_markdown(df: pd.DataFrame) -> str:
    cols = [c for c in df.columns if not c.startswith("_")]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df[cols].iterrows():
        lines.append("| " + " | ".join(str(v) for v in r.values) + " |")
    return "\n".join(lines)


# -------------------------------------------------------------------- figures
def fig_classical_heatmap(df):
    fig, axes = plt.subplots(1, 2, figsize=(style.COL_W, 1.55), sharey=True)
    vmin = min(df["cv_auc"].min(), df["t_test_auc"].min())
    for ax, col, title in zip(axes, ("cv_auc", "t_test_auc"), ("5-fold CV AUC (train)", "Test AUC")):
        M = df.pivot(index="features", columns="classifier", values=col).loc[FEAT_ORDER, CLF_ORDER].values
        h = ax.imshow(M, cmap=style.SEQ_BLUE, vmin=vmin, vmax=1.0, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                frac = (M[i, j] - vmin) / (1 - vmin)
                ax.text(j, i, f"{M[i, j]:.3f}", ha="center", va="center", fontsize=5.8,
                        color="white" if frac > 0.55 else style.TEXT)
        ax.set_xticks(range(4), CLF_ORDER)
        ax.set_yticks(range(4), [FEAT_LABEL[f] for f in FEAT_ORDER])
        ax.set_title(title, fontsize=7)
        ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.tick_params(length=0)
    fig.tight_layout(w_pad=0.4)
    style.save(fig, "fig_classical_heatmap")


def fig_roc(curves):
    fig, ax = plt.subplots(figsize=(style.COL_W * 0.95, 2.35))
    axins = ax.inset_axes([0.45, 0.13, 0.52, 0.5])
    for label, d in curves.items():
        st = style.MODEL_STYLE["Ensemble" if label == "Deep ensemble" else label]
        fpr, tpr, _ = roc_curve(d["test_y"], d["test_p"])
        e = evaluate(d)
        for a in (ax, axins):
            a.plot(fpr, tpr, color=st["color"], ls=st["ls"], lw=1.3, label=f"{label} ({e['test_auc']:.3f})")
            # operating point at the validation-selected threshold
            a.plot(1 - e["spec"], e["sens"], marker=st["marker"], color=st["color"], ms=4.5, mec="white", mew=0.6,
                   ls="none")
    ax.plot([0, 1], [0, 1], color=style.TEXT_2, lw=0.6, ls=":")
    ax.set_xlabel("False-positive rate (1 - specificity)")
    ax.set_ylabel("True-positive rate (sensitivity)")
    ax.set_xlim(-0.01, 1.0), ax.set_ylim(0, 1.01)
    axins.set_xlim(0, 0.5), axins.set_ylim(0.75, 1.0)
    axins.tick_params(labelsize=5.5)
    for sp in axins.spines.values():
        sp.set_visible(True)
        sp.set_color(style.TEXT_2)
        sp.set_linewidth(0.5)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=2, fontsize=5.6, handlelength=2.4,
              columnspacing=1.0, title="Test AUC in brackets; markers = validation-selected operating points",
              title_fontsize=5.6, alignment="left")
    style.save(fig, "fig_roc")


def fig_confusion(curves, best_classical):
    picks = [("Best classical", f"Best classical ({best_classical.replace('_', ', ').upper()})"),
             ("ResNet-18 (ImageNet)", "ResNet-18 (ImageNet)")]
    fig, axes = plt.subplots(1, 2, figsize=(style.COL_W, 1.55))
    for ax, (key, title) in zip(axes, picks):
        d = curves[key]
        thr = youden_threshold(d["val_y"], d["val_p"])
        cm = confusion_matrix(d["test_y"], (d["test_p"] >= thr).astype(int))
        frac = cm / cm.sum(1, keepdims=True)
        ax.imshow(frac, cmap=style.SEQ_BLUE, vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]}\n({frac[i, j]:.0%})", ha="center", va="center", fontsize=6.3,
                        color="white" if frac[i, j] > 0.55 else style.TEXT)
        ax.set_xticks([0, 1], ["Normal", "Pneum."])
        ax.set_yticks([0, 1], ["Normal", "Pneum."])
        ax.set_xlabel("Predicted")
        ax.set_title(title, fontsize=6.5)
        ax.grid(False)
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
    axes[0].set_ylabel("True")
    fig.tight_layout(w_pad=0.8)
    style.save(fig, "fig_confusion")


def fig_val_vs_test(main_df):
    labels = list(main_df["Model"])
    fig, axes = plt.subplots(1, 2, figsize=(style.COL_W, 1.75), sharey=True)
    y = np.arange(len(labels))[::-1]
    for ax, (vcol, tcol, title) in zip(axes, (("_val_auc", "_test_auc", "ROC-AUC"),
                                              ("_val_acc", "_acc", "Accuracy (val-selected thr.)"))):
        v, t = main_df[vcol].values, main_df[tcol].values
        ax.hlines(y, t, v, color=style.GRID, lw=2.2, zorder=1)
        ax.scatter(v, y, color=style.SPLIT_COLORS["val"], marker="o", s=16, zorder=3, label="validation",
                   edgecolor="white", linewidth=0.5)
        ax.scatter(t, y, color=style.SPLIT_COLORS["test"], marker="^", s=18, zorder=3, label="test",
                   edgecolor="white", linewidth=0.5)
        ax.set_title(title, fontsize=7)
        ax.grid(axis="y", visible=False)
        lo = min(t.min(), v.min())
        ax.set_xlim(lo - 0.03, 1.005)
    axes[0].set_yticks(y, labels, fontsize=6.3)
    axes[1].legend(loc="lower left", fontsize=6, handletextpad=0.1)
    fig.tight_layout(w_pad=0.6)
    style.save(fig, "fig_val_vs_test")


def fig_threshold(d, ls_info, label):
    thr_grid = np.linspace(0.01, 0.99, 197)
    S = np.array([[binary_metrics(d["test_y"], d["test_p"], t)[k] for k in ("sens", "spec", "acc")] for t in thr_grid])
    fig, ax = plt.subplots(figsize=(style.COL_W, 1.8))
    names = ("Sensitivity", "Specificity", "Accuracy")
    for i, nm in enumerate(names):
        ax.plot(thr_grid, S[:, i], color=style.SLOTS[i], ls=style.LINESTYLES[i], lw=1.3, label=nm)
    t_val = youden_threshold(d["val_y"], d["val_p"])
    t_oracle = thr_grid[int(np.argmax(S[:, 2]))]
    for t, txt, ls in ((t_val, "val-selected", "--"), (t_oracle, "test-optimal\n(oracle)", ":")):
        ax.axvline(t, color=style.TEXT_2, lw=0.7, ls=ls)
        ax.text(t + 0.012, 0.42, f"{txt}\n{t:.2f}", fontsize=5.6, color=style.TEXT_2, va="bottom")
    ax.set_xlabel(f"Decision threshold on P(pneumonia) - {label}")
    ax.set_ylabel("Test metric")
    ax.set_ylim(0.4, 1.01)
    ax.legend(loc="lower center", ncol=3, fontsize=6, bbox_to_anchor=(0.5, 1.0))
    style.save(fig, "fig_threshold")
    return {"t_val": float(t_val), "t_oracle": float(t_oracle), "acc_oracle": float(S[:, 2].max())}


def few_label_recalibration(d, ks=(10, 20, 50, 100, 200), reps=500, seed=0):
    """Re-select the threshold with k labelled *target* (test-site) images, evaluate on the rest."""
    rng = np.random.default_rng(seed)
    y, p = d["test_y"], d["test_p"]
    out = {}
    for k in ks:
        acc, bal = [], []
        while len(acc) < reps:
            idx = rng.permutation(len(y))
            cal, ev = idx[:k], idx[k:]
            if y[cal].min() == y[cal].max():
                continue
            t = youden_threshold(y[cal], p[cal])
            m = binary_metrics(y[ev], p[ev], t)
            acc.append(m["acc"])
            bal.append(m["bal_acc"])
        out[k] = {"acc_mean": float(np.mean(acc)), "acc_p05": float(np.percentile(acc, 5)),
                  "acc_p95": float(np.percentile(acc, 95)), "bal_mean": float(np.mean(bal))}
    return out


def fig_recalibration(curves, recal):
    fig, ax = plt.subplots(figsize=(style.COL_W, 1.75))
    for label in ("Best classical", "ResNet-18 (ImageNet)"):
        st = style.MODEL_STYLE[label]
        r = recal[label]
        ks = sorted(r)
        mu = [r[k]["acc_mean"] for k in ks]
        lo = [r[k]["acc_p05"] for k in ks]
        hi = [r[k]["acc_p95"] for k in ks]
        ax.fill_between(ks, lo, hi, color=st["color"], alpha=0.15, lw=0)
        ax.plot(ks, mu, color=st["color"], ls=st["ls"], marker=st["marker"], ms=3.5, mec="white", mew=0.5,
                label=f"{label}: k target labels")
        e = evaluate(curves[label])
        ax.axhline(e["acc"], color=st["color"], lw=0.8, ls=(0, (1, 2)))
    ax.set_xscale("log")
    ax.set_xticks([10, 20, 50, 100, 200], ["10", "20", "50", "100", "200"])
    ax.minorticks_off()
    ax.set_xlim(8, 240)
    ax.set_xlabel("Labeled test-site images used to re-select the threshold (k)")
    ax.set_ylabel("Accuracy on the\nremaining test images")
    from matplotlib.lines import Line2D

    handles, labels = ax.get_legend_handles_labels()
    handles.append(Line2D([], [], color=style.TEXT_2, lw=0.8, ls=(0, (1, 2))))
    labels.append("dotted: validation-selected threshold")
    ax.legend(handles, labels, loc="lower right", fontsize=5.6)
    style.save(fig, "fig_recalibration")


def fig_calibration(curves):
    fig, ax = plt.subplots(figsize=(style.COL_W * 0.62, 1.95))
    bins = np.linspace(0, 1, 11)
    for k, label in enumerate(["Best classical", "ResNet-18 (ImageNet)", "Deep ensemble"]):
        d = curves[label]
        st = style.MODEL_STYLE["Ensemble" if label == "Deep ensemble" else label]
        idx = np.clip(np.digitize(d["test_p"], bins[1:-1]), 0, 9)
        xs, ys = [], []
        for b in range(10):
            m = idx == b
            if m.sum() >= 5:
                xs.append(d["test_p"][m].mean())
                ys.append(d["test_y"][m].mean())
        e = expected_calibration_error(d["test_y"], d["test_p"])
        ax.plot(xs, ys, color=st["color"], ls=st["ls"], marker=st["marker"], ms=3.5, mec="white", mew=0.5,
                label=f"{label.replace('ResNet-18 ', 'ResNet ')}\nECE {e:.3f}")
    ax.plot([0, 1], [0, 1], color=style.TEXT_2, lw=0.6, ls=":")
    ax.set_xlabel("Mean predicted P(pneumonia)")
    ax.set_ylabel("Observed pneumonia rate")
    ax.set_xlim(0, 1), ax.set_ylim(0, 1)
    ax.legend(loc="upper left", fontsize=5.2, handlelength=2.0, labelspacing=0.5)
    style.save(fig, "fig_calibration")


def fig_learning_curves():
    fig, axes = plt.subplots(1, 2, figsize=(style.COL_W, 1.55))
    for label, cfg in DEEP_MAIN.items():
        st = style.MODEL_STYLE[label]
        H = [json.loads((RESULTS / "histories" / f"{n}.json").read_text()) for n in seeds_of(cfg)]
        if not H:
            continue
        ep = np.array([h["epoch"] for h in H[0]])
        for ax, key in zip(axes, ("train_loss", "val_auc")):
            Y = np.array([[h[key] for h in run] for run in H])
            mu, sd = Y.mean(0), Y.std(0)
            ax.plot(ep, mu, color=st["color"], ls=st["ls"], lw=1.2, label=label)
            ax.fill_between(ep, mu - sd, mu + sd, color=st["color"], alpha=0.15, lw=0)
    axes[0].set_ylabel("Training loss (weighted BCE)")
    axes[1].set_ylabel("Validation AUC")
    axes[1].set_ylim(0.95, 1.0)
    for ax in axes:
        ax.set_xlabel("Epoch")
    axes[0].legend(fontsize=5.5, loc="upper right")
    fig.tight_layout(w_pad=0.8)
    style.save(fig, "fig_learning_curves")


# ----------------------------------------------------------------------- main
def main():
    style.apply()
    cdf, best_classical = classical_table()
    main_df, curves = main_table(best_classical)
    abl = ablation_table()

    ref = curves["ResNet-18 (ImageNet)"]
    stats = {"best_classical": best_classical, "ci95": {}, "comparisons": {}, "label_shift": {}}
    for label, d in curves.items():
        thr = youden_threshold(d["val_y"], d["val_p"])
        stats["ci95"][label] = bootstrap_ci(d["test_y"], d["test_p"], thr)
    pairs = [("ResNet-18 (ImageNet)", "Best classical"), ("ResNet-18 (ImageNet)", "ResNet-18 (scratch)"),
             ("ResNet-18 (ImageNet)", "Small CNN"), ("Deep ensemble", "ResNet-18 (ImageNet)"),
             ("Deep ensemble", "Best classical")]
    for a, b in pairs:
        da, db = curves[a], curves[b]
        dauc, ci, p = paired_bootstrap_auc_diff(da["test_y"], da["test_p"], db["test_p"])
        ya = (da["test_p"] >= youden_threshold(da["val_y"], da["val_p"])).astype(int)
        yb = (db["test_p"] >= youden_threshold(db["val_y"], db["val_p"])).astype(int)
        n01, n10, pm = mcnemar_test(da["test_y"], ya, yb)
        stats["comparisons"][f"{a} vs {b}"] = {"delta_auc": dauc, "ci95": ci, "p_boot": p,
                                               "mcnemar_a_only_right": n01, "mcnemar_b_only_right": n10,
                                               "mcnemar_p": pm}
    for label in ("Best classical", "ResNet-18 (ImageNet)", "Deep ensemble"):
        d = curves[label]
        ls = label_shift_adapt(d)
        m_cal = binary_metrics(d["test_y"], ls["test_p_cal"], 0.5)
        m_adj = binary_metrics(d["test_y"], ls["test_p_adj"], 0.5)
        stats["label_shift"][label] = {
            "prior_src": ls["prior_src"], "prior_est": ls["prior_est"], "prior_true": ls["prior_true"],
            "calibrated@0.5": {k: m_cal[k] for k in ("acc", "sens", "spec", "f1", "bal_acc")},
            "adapted@0.5": {k: m_adj[k] for k in ("acc", "sens", "spec", "f1", "bal_acc")},
            "val_thr": {k: v for k, v in evaluate(d).items() if k in ("acc", "sens", "spec", "f1", "bal_acc")},
            "ece_cal": expected_calibration_error(d["test_y"], ls["test_p_cal"]),
            "ece_adj": expected_calibration_error(d["test_y"], ls["test_p_adj"]),
        }
    stats["threshold"] = fig_threshold(ref, None, "ResNet-18 (ImageNet)")
    stats["few_label_recalibration"] = {lab: few_label_recalibration(curves[lab])
                                        for lab in ("Best classical", "ResNet-18 (ImageNet)", "Deep ensemble")}
    fig_recalibration(curves, stats["few_label_recalibration"])
    # How flat is Youden's J on validation? (range of thresholds within 0.005 of the maximum)
    stats["val_youden_plateau"] = {}
    for lab, d in curves.items():
        fpr, tpr, thr = roc_curve(d["val_y"], d["val_p"])
        j = tpr - fpr
        ok = thr[(j >= j.max() - 0.005) & np.isfinite(thr)]
        stats["val_youden_plateau"][lab] = {"j_max": float(j.max()), "thr_min": float(ok.min()),
                                            "thr_max": float(min(ok.max(), 1.0)), "chosen": youden_threshold(d["val_y"], d["val_p"])}
    write_json(stats, RESULTS / "stats.json")

    main_df.to_csv(RESULTS / "table_main.csv", index=False)
    abl.to_csv(RESULTS / "table_ablation.csv", index=False)
    cl = cdf[["features", "classifier", "n_features", "best_params", "cv_auc", "cv_auc_std", "val_auc", "t_test_auc",
              "t_acc", "t_sens", "t_spec"]].round(4)
    md = ["# Results summary (auto-generated by src/evaluate.py)\n",
          f"Best classical model (by 5-fold CV AUC on train): **{best_classical}**\n",
          "## Main comparison (test split, threshold selected on validation)\n", to_markdown(main_df),
          "\n## Ablations of ResNet-18 (ImageNet)\n", to_markdown(abl),
          "\n## Classical grid\n", to_markdown(cl),
          "\n## Statistics\n```json\n" + json.dumps(stats, indent=2, default=float) + "\n```\n"]
    (RESULTS / "summary.md").write_text("\n".join(md))

    fig_classical_heatmap(cdf)
    fig_roc(curves)
    fig_confusion(curves, best_classical)
    fig_val_vs_test(main_df)
    fig_calibration(curves)
    fig_learning_curves()
    print((RESULTS / "summary.md").read_text())


if __name__ == "__main__":
    main()
