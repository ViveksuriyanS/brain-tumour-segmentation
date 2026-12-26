"""Pictures of scans with predicted and reference masks."""

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

COLOURS = ["#2a9d8f", "#e9c46a", "#e63946", "#4361ee", "#f3722c"]


def overlay(ax, img, label, cfg, z, title):
    lo, hi = np.percentile(img, [1, 99.5])
    ax.imshow(img[:, :, z].T, cmap="gray", origin="lower", vmin=lo, vmax=max(hi, lo + 1e-6))
    for i, (_, value) in enumerate(cfg["write_order"]):
        m = np.ma.masked_where(label[:, :, z] != value, np.ones(label.shape[:2]))
        ax.imshow(m.T, cmap=matplotlib.colors.ListedColormap([COLOURS[i % 5]]), origin="lower", alpha=0.55)
    ax.set_title(title, fontsize=10)
    ax.axis("off")


def comparison_figure(img, true, pred, cfg, title, path):
    """Save scan, reference and prediction side by side at the slice with most tumour."""
    z = int(np.argmax((true > 0).sum((0, 1))))
    fig, ax = plt.subplots(1, 3, figsize=(10, 3.8))
    overlay(ax[0], img, np.zeros_like(true), cfg, z, title)
    overlay(ax[1], img, true, cfg, z, "Reference label")
    overlay(ax[2], img, pred, cfg, z, "Model")
    order = cfg["write_order"]
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLOURS[i % len(COLOURS)]) for i in range(len(order))]
    names = [cfg["label_names"].get(value, region) for region, value in order]
    fig.legend(handles, names, loc="lower center", ncol=5, fontsize=8)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path, dpi=110)
    plt.close(fig)
