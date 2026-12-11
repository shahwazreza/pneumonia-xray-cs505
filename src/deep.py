"""Deep models: a small CNN, ResNet-18 from scratch and ImageNet-pretrained ResNet-18.

Each configuration is trained with several seeds. The checkpoint with the best
validation ROC-AUC is kept; validation and test probabilities are saved for evaluation.

Usage:
    python -m src.deep --config resnet18_imagenet --seeds 0 1 2
    python -m src.deep --list
"""
from __future__ import annotations

import argparse
import copy
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

from .common import CKPT_DIR, RESULTS, load_split, save_predictions, set_seed, write_json
from sklearn.metrics import roc_auc_score

torch.set_num_threads(os.cpu_count() or 4)

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

# Main comparison at 64x64, the same input the classical descriptors see. 15 epochs each
# (sized for a 4-core CPU without GPU).
BASE = dict(epochs=15, batch=64, weight_decay=1e-4, aug=True, weighted=True)
CONFIGS = {
    # main comparison
    "small_cnn": dict(arch="small_cnn", pretrained=False, size=64, lr=1e-3),
    "resnet18_scratch": dict(arch="resnet18", pretrained=False, size=64, lr=1e-3),
    "resnet18_imagenet": dict(arch="resnet18", pretrained=True, size=64, lr=3e-4),
    # ablations of the pretrained ResNet-18 (one factor changed at a time)
    "abl_imagenet_128px": dict(arch="resnet18", pretrained=True, size=128, lr=3e-4),
    "abl_imagenet_noaug": dict(arch="resnet18", pretrained=True, size=64, lr=3e-4, aug=False),
    "abl_imagenet_noweight": dict(arch="resnet18", pretrained=True, size=64, lr=3e-4, weighted=False),
}


# ----------------------------------------------------------------------- models
class SmallCNN(nn.Module):
    """Four VGG-style blocks (2x conv3x3-BN-ReLU + max-pool), global average pooling, linear head."""

    def __init__(self, widths=(16, 32, 64, 128), dropout=0.3):
        super().__init__()
        layers, cin = [], 3
        for c in widths:
            layers += [
                nn.Conv2d(cin, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU(inplace=True),
                nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            ]
            cin = c
        self.features = nn.Sequential(*layers)
        self.pool = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(cin, 1))

    def embed(self, x):
        return self.pool(self.features(x))

    def forward(self, x):
        return self.head(self.embed(x)).squeeze(1)


class ResNet18(nn.Module):
    def __init__(self, pretrained: bool):
        super().__init__()
        m = torchvision.models.resnet18(weights="IMAGENET1K_V1" if pretrained else None)
        m.fc = nn.Identity()
        self.backbone = m
        self.head = nn.Linear(512, 1)

    def embed(self, x):
        return self.backbone(x)

    def forward(self, x):
        return self.head(self.embed(x)).squeeze(1)


def build_model(cfg) -> nn.Module:
    return SmallCNN() if cfg["arch"] == "small_cnn" else ResNet18(cfg["pretrained"])


# ------------------------------------------------------------------ data / aug
def to_tensor(imgs: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(imgs).float().div_(255.0).unsqueeze(1)  # N,1,H,W in [0,1]


def normalize(x: torch.Tensor) -> torch.Tensor:
    """Grey -> 3 channels, ImageNet statistics (used for every model for comparability)."""
    return (x.expand(-1, 3, -1, -1) - IMAGENET_MEAN) / IMAGENET_STD


def augment(x: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Per-sample random affine (rot +-10 deg, scale +-10 %, shift +-8 %) and brightness/contrast +-10 %.

    No horizontal flips: they would move the heart to the wrong side of the chest.
    """
    b = x.shape[0]
    u = lambda *s: torch.rand(*s, generator=gen) * 2 - 1  # noqa: E731  uniform(-1, 1)
    ang = u(b) * math.radians(10)
    scale = 1 + u(b) * 0.10
    tx, ty = u(b) * 0.16, u(b) * 0.16  # normalised coords span 2 -> 8 % of the width
    cos, sin = torch.cos(ang) / scale, torch.sin(ang) / scale
    theta = torch.stack([torch.stack([cos, -sin, tx], 1), torch.stack([sin, cos, ty], 1)], 1)
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    x = F.grid_sample(x, grid, padding_mode="border", align_corners=False)
    mean = x.mean(dim=(2, 3), keepdim=True)
    x = (x - mean) * (1 + u(b, 1, 1, 1) * 0.1) + mean
    x = x * (1 + u(b, 1, 1, 1) * 0.1)
    return x.clamp_(0, 1)


@torch.no_grad()
def predict(model: nn.Module, X: torch.Tensor, batch: int = 256) -> np.ndarray:
    model.eval()
    out = [torch.sigmoid(model(normalize(X[i:i + batch]))) for i in range(0, len(X), batch)]
    return torch.cat(out).numpy()


@torch.no_grad()
def embed(model: nn.Module, X: torch.Tensor, batch: int = 256) -> np.ndarray:
    model.eval()
    return torch.cat([model.embed(normalize(X[i:i + batch])) for i in range(0, len(X), batch)]).numpy()


# --------------------------------------------------------------------- training
def train_one(config: str, seed: int, epochs: int | None = None, limit: int | None = None) -> dict:
    cfg = {**BASE, **CONFIGS[config]}
    if epochs is not None:
        cfg["epochs"] = epochs
    set_seed(seed)
    gen = torch.Generator().manual_seed(seed)

    (xtr, ytr), (xva, yva), (xte, yte) = (load_split(s, cfg["size"]) for s in ("train", "val", "test"))
    if limit:  # smoke tests only
        xtr, ytr = xtr[:limit], ytr[:limit]
    Xtr, Xva, Xte = to_tensor(xtr), to_tensor(xva), to_tensor(xte)
    Ytr = torch.from_numpy(ytr).float()

    model = build_model(cfg)
    steps_per_epoch = math.ceil(len(Xtr) / cfg["batch"])
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=cfg["epochs"] * steps_per_epoch,
                                                pct_start=0.1, anneal_strategy="cos")
    pos_weight = torch.tensor((ytr == 0).sum() / (ytr == 1).sum()) if cfg["weighted"] else torch.tensor(1.0)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    best = {"auc": -1.0, "loss": float("inf"), "epoch": -1, "state": None}
    history = []
    t_start = time.time()
    for epoch in range(cfg["epochs"]):
        model.train()
        t0, run_loss = time.time(), 0.0
        perm = torch.randperm(len(Xtr), generator=gen)
        for i in range(0, len(Xtr), cfg["batch"]):
            idx = perm[i:i + cfg["batch"]]
            xb = Xtr[idx]
            if cfg["aug"]:
                xb = augment(xb, gen)
            loss = criterion(model(normalize(xb)), Ytr[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            run_loss += loss.item() * len(idx)
        p_va = predict(model, Xva)
        va_auc = roc_auc_score(yva, p_va)
        va_loss = float(F.binary_cross_entropy(torch.from_numpy(p_va).clamp(1e-6, 1 - 1e-6),
                                               torch.from_numpy(yva).float()))
        history.append({"epoch": epoch + 1, "train_loss": run_loss / len(Xtr), "val_auc": va_auc,
                        "val_loss": va_loss, "sec": time.time() - t0})
        if va_auc > best["auc"] + 1e-4 or (abs(va_auc - best["auc"]) <= 1e-4 and va_loss < best["loss"]):
            best = {"auc": va_auc, "loss": va_loss, "epoch": epoch + 1, "state": copy.deepcopy(model.state_dict())}
        print(f"[{config} s{seed}] ep {epoch + 1:2d} train_loss={history[-1]['train_loss']:.4f} "
              f"val_auc={va_auc:.4f} val_loss={va_loss:.4f} ({history[-1]['sec']:.0f}s)", flush=True)

    model.load_state_dict(best["state"])
    p_va, p_te = predict(model, Xva), predict(model, Xte)
    name = f"{config}_s{seed}"
    if limit is None:
        save_predictions(name, "deep", yva, p_va, yte, p_te, config=config, seed=seed, best_epoch=best["epoch"],
                         train_minutes=(time.time() - t_start) / 60, n_params=sum(p.numel() for p in model.parameters()),
                         **{k: v for k, v in cfg.items()})
        (RESULTS / "histories").mkdir(exist_ok=True)
        write_json(history, RESULTS / "histories" / f"{name}.json")
        torch.save(model.state_dict(), CKPT_DIR / f"{name}.pt")
    print(f"[{config} s{seed}] best epoch {best['epoch']} val_auc={best['auc']:.4f} "
          f"test_auc={roc_auc_score(yte, p_te):.4f} total {(time.time() - t_start) / 60:.1f} min", flush=True)
    return {"name": name, "best_epoch": best["epoch"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", nargs="+", default=["small_cnn", "resnet18_scratch", "resnet18_imagenet"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None, help="train on the first N images (smoke test)")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    if a.list:
        for k, v in CONFIGS.items():
            print(k, {**BASE, **v})
        return
    for config in a.config:
        for seed in a.seeds:
            train_one(config, seed, a.epochs, a.limit)


if __name__ == "__main__":
    main()
