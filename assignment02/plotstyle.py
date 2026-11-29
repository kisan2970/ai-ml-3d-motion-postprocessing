"""그림 공통 스타일 (색, 글꼴)과 간단한 뼈대 그리기 함수."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import motionlib as m

# 색: raw 회색, 수업 방법 주황, 개선 방법 파랑
RAW, PROV, OURS = "#8A8A8A", "#C8641A", "#006CB8"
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
    """앞에서 본 뼈대 (x 오른쪽, y 위)."""
    for i, (a, b) in enumerate(m.DRAW_BONES):
        ax.plot([pose[a, 0] + x_off, pose[b, 0] + x_off], [pose[a, 1], pose[b, 1]], color=color, lw=lw,
                alpha=alpha, solid_capstyle="round", label=label if i == 0 else None)
    head = pose[0]
    ax.scatter([head[0] + x_off], [head[1]], s=40, color=color, alpha=alpha, zorder=3)


# 바닥선 그리기
def floor_line(ax, xmin, xmax, y=0.0, label="floor (y = 0)"):
    ax.axhline(y, color=FLOOR, lw=3, zorder=0)
    ax.text(xmax, y + 0.02, label, ha="right", va="bottom", color=MUTED, fontsize=8)


# figures 폴더에 저장
def save(fig, name):
    path = m.FIGS / name
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", path)
    return path
