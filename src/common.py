"""Shared paths, data loading, metrics and bookkeeping used by every experiment."""
from __future__ import annotations

import json
import os
import random
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RESULTS = ROOT / "results"
PRED_DIR = RESULTS / "predictions"
CKPT_DIR = RESULTS / "checkpoints"
FEAT_DIR = RESULTS / "features"
FIG_DIR = ROOT / "figures"
for _d in (DATA_DIR, RESULTS, PRED_DIR, CKPT_DIR, FEAT_DIR, FIG_DIR):
    _d.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = ["Normal", "Pneumonia"]
SPLITS = ("train", "val", "test")


# --------------------------------------------------------------------------- data
def load_split(split: str, size: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """Return (images uint8 [N,H,W], labels int64 [N]) for an official MedMNIST split.

    Labels: 0 = normal, 1 = pneumonia. The archive is downloaded on first use.
    """
    path = DATA_DIR / f"pneumoniamnist_{size}.npz"
    if not path.exists():
        from medmnist import PneumoniaMNIST  # downloads into DATA_DIR

        PneumoniaMNIST(split="train", download=True, size=size, root=str(DATA_DIR))
    with np.load(path) as z:
        return z[f"{split}_images"], z[f"{split}_labels"].ravel().astype(np.int64)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass


# ------------------------------------------------------------------------ metrics
def binary_metrics(y: np.ndarray, p: np.ndarray, thr: float = 0.5) -> dict:
    """Threshold-dependent and threshold-free metrics for a binary classifier."""
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    yhat = (p >= thr).astype(int)
    tp = int(((yhat == 1) & (y == 1)).sum())
    tn = int(((yhat == 0) & (y == 0)).sum())
    fp = int(((yhat == 1) & (y == 0)).sum())
    fn = int(((yhat == 0) & (y == 1)).sum())
    sens = tp / max(tp + fn, 1)
    spec = tn / max(tn + fp, 1)
    prec = tp / max(tp + fp, 1)
    f1 = 2 * prec * sens / max(prec + sens, 1e-12)
    return {
        "auc": float(roc_auc_score(y, p)),
        "acc": (tp + tn) / len(y),
        "sens": sens,
        "spec": spec,
        "prec": prec,
        "f1": f1,
        "bal_acc": (sens + spec) / 2,
        "thr": float(thr),
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
    }


def youden_threshold(y: np.ndarray, p: np.ndarray) -> float:
    """Threshold maximising Youden's J = sensitivity + specificity - 1."""
    fpr, tpr, thr = roc_curve(y, p)
    j = tpr - fpr
    t = float(thr[int(np.argmax(j))])
    return float(np.clip(t, 1e-6, 1 - 1e-6))


def expected_calibration_error(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, bins[1:-1]), 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(ece)


def bootstrap_ci(y, p, thr, n_boot: int = 2000, seed: int = 0, keys=("auc", "acc", "sens", "spec", "f1")):
    """Percentile 95% CIs from a non-parametric bootstrap over test cases."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    p = np.asarray(p)
    stats = {k: [] for k in keys}
    n = len(y)
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        if y[i].min() == y[i].max():
            continue
        m = binary_metrics(y[i], p[i], thr)
        for k in keys:
            stats[k].append(m[k])
    return {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for k, v in stats.items()}


def paired_bootstrap_auc_diff(y, p_a, p_b, n_boot: int = 2000, seed: int = 0):
    """95% CI and two-sided p-value for AUC(a) - AUC(b) on the same cases."""
    rng = np.random.default_rng(seed)
    n = len(y)
    diffs = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        if y[i].min() == y[i].max():
            continue
        diffs.append(roc_auc_score(y[i], p_a[i]) - roc_auc_score(y[i], p_b[i]))
    diffs = np.array(diffs)
    obs = roc_auc_score(y, p_a) - roc_auc_score(y, p_b)
    pval = 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())
    return float(obs), (float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))), float(min(pval, 1.0))


def mcnemar_test(y, yhat_a, yhat_b):
    """Exact (binomial) McNemar test on discordant pairs."""
    from scipy.stats import binomtest

    a_right = yhat_a == y
    b_right = yhat_b == y
    n01 = int((a_right & ~b_right).sum())
    n10 = int((~a_right & b_right).sum())
    if n01 + n10 == 0:
        return n01, n10, 1.0
    return n01, n10, float(binomtest(n01, n01 + n10, 0.5).pvalue)


# --------------------------------------------------------------------- bookkeeping
def save_predictions(name: str, family: str, val_y, val_p, test_y, test_p, **meta) -> None:
    np.savez(
        PRED_DIR / f"{name}.npz",
        val_y=np.asarray(val_y), val_p=np.asarray(val_p, dtype=np.float32),
        test_y=np.asarray(test_y), test_p=np.asarray(test_p, dtype=np.float32),
    )
    meta = {"name": name, "family": family, **meta}
    (PRED_DIR / f"{name}.json").write_text(json.dumps(meta, indent=2, default=float))


def load_predictions(name: str) -> dict:
    with np.load(PRED_DIR / f"{name}.npz") as z:
        d = {k: z[k] for k in z.files}
    d["meta"] = json.loads((PRED_DIR / f"{name}.json").read_text())
    return d


def write_json(obj, path: Path) -> None:
    path.write_text(json.dumps(obj, indent=2, default=float))
