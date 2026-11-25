"""Shared matplotlib style + 3D skeleton drawing."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import motionlib as m

RAW, PROV, OURS = "#8A8A8A", "#C8641A", "#006CB8"   # raw = neutral (always dashed), provided = orange, ours = template blue
INK, MUTED, GRID, FLOOR = "#2B2B2B", "#6B6B6B", "#E4E4E4", "#9DB8CC"
BAD = "#B3261E"

plt.rcParams.update({
    "font.family": "Arial", "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold",
    "axes.edgecolor": "#BBBBBB", "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "legend.frameon": False, "lines.linewidth": 1.6, "savefig.dpi": 220,
    "axes.titlelocation": "left",
})


def skeleton_side(ax, pose, color, lw=2.0, alpha=1.0, x_off=0.0, label=None):
    """Front view (x right, y up) of one pose."""
    for i, (a, b) in enumerate(m.DRAW_BONES):
        ax.plot([pose[a, 0] + x_off, pose[b, 0] + x_off], [pose[a, 1], pose[b, 1]], color=color, lw=lw,
                alpha=alpha, solid_capstyle="round", label=label if i == 0 else None)
    head = pose[0]
    ax.scatter([head[0] + x_off], [head[1]], s=40, color=color, alpha=alpha, zorder=3)


def floor_line(ax, xmin, xmax, y=0.0, label="floor (y = 0)"):
    ax.axhline(y, color=FLOOR, lw=3, zorder=0)
    ax.text(xmax, y + 0.02, label, ha="right", va="bottom", color=MUTED, fontsize=8)


def save(fig, name):
    path = m.FIGS / name
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", path)
    return path
