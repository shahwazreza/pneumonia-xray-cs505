"""Grad-CAM (Selvaraju et al., 2017) for an ImageNet-pretrained ResNet-18 run.

Produces a figure of confident true/false positives/negatives from the test split and a
crude quantitative check of where the evidence lies (share of saliency in the central
region of the image vs. its border, where text markers and collimation edges sit).

The map is taken from ``layer3`` by default: with 64x64 inputs ``layer4`` is only 2x2,
and a bilinearly upsampled 2x2 map is (nearly) planar, so any centred-region statistic
collapses to the region's area fraction. ``layer3`` gives 4x4 maps at 64 px and 8x8 at 128 px.

Usage:  python -m src.gradcam [--run resnet18_imagenet_s0] [--layer layer3]
"""
from __future__ import annotations

import argparse

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

from . import style
from .common import CKPT_DIR, RESULTS, load_predictions, load_split, write_json, youden_threshold
from .deep import ResNet18, normalize, to_tensor

RUN = "resnet18_imagenet_s0"
LAYER = "layer3"


class GradCAM:
    def __init__(self, model, layer):
        self.model, self.acts, self.grads = model, None, None
        layer.register_forward_hook(lambda m, i, o: setattr(self, "acts", o))
        layer.register_full_backward_hook(lambda m, gi, go: setattr(self, "grads", go[0]))

    def __call__(self, x: torch.Tensor, sign: float) -> np.ndarray:
        self.model.zero_grad(set_to_none=True)
        logit = self.model(x)
        (sign * logit).sum().backward()
        w = self.grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((w * self.acts).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
        cam = cam - cam.amin(dim=(1, 2), keepdim=True)
        return (cam / cam.amax(dim=(1, 2), keepdim=True).clamp_min(1e-8)).detach().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=RUN)
    ap.add_argument("--layer", default=LAYER)
    a = ap.parse_args()
    style.apply()
    model = ResNet18(pretrained=False)
    model.load_state_dict(torch.load(CKPT_DIR / f"{a.run}.pt", map_location="cpu"))
    model.eval()
    cam = GradCAM(model, getattr(model.backbone, a.layer))

    pred = load_predictions(a.run)
    size = int(pred["meta"].get("size", 64))
    imgs, y = load_split("test", size)
    imgs_hr = load_split("test", 128)[0]  # higher-resolution copy, display only
    p = pred["test_p"]
    thr = youden_threshold(pred["val_y"], pred["val_p"])
    yhat = (p >= thr).astype(int)

    # Saliency for the predicted class on every test image.
    X = to_tensor(imgs)
    cams = np.concatenate([cam(normalize(X[i:i + 64]), 1.0) for i in range(0, len(X), 64)])
    cams_pred = cams.copy()
    neg = np.where(yhat == 0)[0]
    for i in range(0, len(neg), 64):
        idx = neg[i:i + 64]
        cams_pred[idx] = cam(normalize(X[idx]), -1.0)
    H = imgs.shape[1]
    b = int(round(0.15 * H))
    inner = np.zeros((H, H), bool)
    inner[b:H - b, b:H - b] = True
    total = cams_pred.sum((1, 2))
    valid = total > 1e-6  # an all-zero map carries no location information
    central_share = np.where(valid, (cams_pred * inner).sum((1, 2)) / total.clip(1e-8), np.nan)
    out = {"run": a.run, "layer": a.layer, "map_size": int(cam.acts.shape[-1]), "threshold": thr,
           "central_area_fraction": float(inner.mean()), "n_empty_maps": int((~valid).sum()),
           "central_saliency_share_mean": float(np.nanmean(central_share)),
           "central_saliency_share_by_outcome": {}}

    groups = {"TP": (y == 1) & (yhat == 1), "TN": (y == 0) & (yhat == 0),
              "FP": (y == 0) & (yhat == 1), "FN": (y == 1) & (yhat == 0)}
    for g, m in groups.items():
        mv = m & valid
        out["central_saliency_share_by_outcome"][g] = {
            "n": int(m.sum()), "n_empty": int((m & ~valid).sum()),
            "mean": float(central_share[mv].mean()) if mv.any() else None,
            "sd": float(central_share[mv].std()) if mv.any() else None}
    suffix = "" if (a.run, a.layer) == (RUN, LAYER) else f"_{a.run}_{a.layer}"
    write_json(out, RESULTS / f"gradcam{suffix}.json")
    print(out)

    # Figure: two most confident examples per outcome.
    picks = []
    for g, m in groups.items():
        idx = np.where(m)[0]
        conf = np.abs(p[idx] - thr)
        picks += [(g, i) for i in idx[np.argsort(-conf)[:1]]]
    fig, axes = plt.subplots(2, len(picks), figsize=(style.COL_W, 1.82))
    for k, (g, i) in enumerate(picks):
        for r in range(2):
            ax = axes[r, k]
            ax.imshow(imgs_hr[i], cmap="gray", vmin=0, vmax=255, extent=(0, 1, 1, 0))
            if r == 1:
                ax.imshow(cams_pred[i], cmap="inferno", alpha=0.45, vmin=0, vmax=1, extent=(0, 1, 1, 0))
            ax.set_xticks([]), ax.set_yticks([]), ax.grid(False)
            for sp in ax.spines.values():
                sp.set_visible(False)
        axes[0, k].set_title(f"{g}  p={p[i]:.2f}", fontsize=6.5)
    axes[0, 0].set_ylabel("Input", fontsize=7)
    axes[1, 0].set_ylabel("Grad-CAM", fontsize=7)
    fig.subplots_adjust(wspace=0.04, hspace=0.04)
    style.save(fig, f"fig_gradcam{suffix}")


if __name__ == "__main__":
    main()
