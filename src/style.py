"""Single figure style for the paper: print-safe palette, thin marks, recessive axes.

Categorical colours follow a fixed, colour-vision-deficiency-validated slot order and are
always paired with a line style / marker so identity survives grayscale printing.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"

# Categorical slots, fixed order (never cycled).
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
LINESTYLES = ["-", "--", "-.", ":", (0, (5, 1, 1, 1, 1, 1))]
MARKERS = ["o", "s", "^", "D", "v"]

CLASS_COLORS = {"Normal": SLOTS[0], "Pneumonia": SLOTS[1]}
SPLIT_COLORS = {"train": SLOTS[0], "val": SLOTS[1], "test": SLOTS[2]}

# Entity -> colour, stable across every figure.
MODEL_STYLE = {
    "Best classical": dict(color=SLOTS[0], ls=LINESTYLES[0], marker=MARKERS[0]),
    "Small CNN": dict(color=SLOTS[1], ls=LINESTYLES[1], marker=MARKERS[1]),
    "ResNet-18 (scratch)": dict(color=SLOTS[2], ls=LINESTYLES[2], marker=MARKERS[2]),
    "ResNet-18 (ImageNet)": dict(color=SLOTS[3], ls=LINESTYLES[3], marker=MARKERS[3]),
    "Ensemble": dict(color=SLOTS[4], ls=LINESTYLES[4], marker=MARKERS[4]),
}

# Single-hue sequential blue ramp (light -> dark).
BLUE_RAMP = ["#f4f9ff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
SEQ_BLUE = LinearSegmentedColormap.from_list("seq_blue", BLUE_RAMP)

COL_W = 3.39   # one column of the ISBI template, inches
FULL_W = 7.0   # both columns


def apply():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 7.5,
        "axes.titlesize": 8,
        "axes.labelsize": 7.5,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 6.8,
        "text.color": TEXT,
        "axes.labelcolor": TEXT,
        "axes.edgecolor": TEXT_2,
        "axes.linewidth": 0.6,
        "xtick.color": TEXT_2,
        "ytick.color": TEXT_2,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.5,
        "axes.axisbelow": True,
        "lines.linewidth": 1.4,
        "lines.markersize": 4,
        "legend.frameon": False,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
    })


def save(fig, name):
    from .common import FIG_DIR

    fig.savefig(FIG_DIR / f"{name}.png")
    fig.savefig(FIG_DIR / f"{name}.pdf")
    plt.close(fig)
