"""Bonus - better visualization.

  figures/fig5_keyframes.png   video | raw | provided | ours, 3D with floor, ground shadow and contact markers
  figures/compare_jumprope.gif / compare_dance.gif   animated 4-panel comparison (for the README / slides)

python s5_visualize.py           (stills + both GIFs)
python s5_visualize.py --stills  (stills only)
"""
import sys

import cv2
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

import motionlib as m
from plotstyle import BAD, MUTED, OURS, PROV, RAW, plt, save

R = m.RESULTS
CONTACT = "#2E8B57"


def load(name):
    raw = np.load(R / f"{name}_raw.npy")
    kept = np.load(R / f"{name}_ours_stages.npz")["kept"]
    prov = np.load(R / f"{name}_provided.npy")
    ours = np.load(R / f"{name}_ours.npy")
    # put raw / provided back on the video time axis (missing frames -> previous pose, shown as 'dropped')
    full = np.searchsorted(kept, np.arange(len(ours)), side="right") - 1
    full = np.clip(full, 0, len(kept) - 1)
    dropped = ~np.isin(np.arange(len(ours)), kept)
    return dict(raw=raw[full], provided=prov[full], ours=ours, dropped=dropped)


def video_frames(name, idx):
    cap = cv2.VideoCapture(str(m.ROOT / "data" / "raw_videos" / f"{name}.mp4"))
    out = {}
    for f in sorted(set(int(i) for i in idx)):
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, im = cap.read()
        out[f] = im[..., ::-1]
    return out


def crop_person(im, img_pts):
    h, w = im.shape[:2]
    x0, y0 = np.nanmin(img_pts, 0)
    x1, y1 = np.nanmax(img_pts, 0)
    cx, cy, s = (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0) * 0.65
    a, b = int(max(cx - s, 0)), int(min(cx + s, w))
    c, d = int(max(cy - s, 0)), int(min(cy + s, h))
    return im[c:d, a:b]


def draw3d(ax, pose, color, floor=0.0, centre=None, shadow=True, dashed=False, zlim=(-1.0, 1.4)):
    """matplotlib 3D: X = x, Y = -z (depth), Z = y (up)."""
    ax.cla()
    cx, cz = (pose[23, [0, 2]] + pose[24, [0, 2]]) / 2 if centre is None else centre
    g = np.linspace(-0.8, 0.8, 9)
    for v in g:
        ax.plot([cx - 0.8, cx + 0.8], [-(cz + v)] * 2, [floor] * 2, color="#C9D6E0", lw=0.6)
        ax.plot([cx + v] * 2, [-(cz - 0.8), -(cz + 0.8)], [floor] * 2, color="#C9D6E0", lw=0.6)
    X, Y, Z = pose[:, 0], -pose[:, 2], pose[:, 1]
    if shadow:
        for a, b in m.DRAW_BONES:
            ax.plot([X[a], X[b]], [Y[a], Y[b]], [floor, floor], color="#B0B0B0", lw=2.2, alpha=0.5)
    for a, b in m.DRAW_BONES:
        below = Z[a] < floor - 0.01 and Z[b] < floor - 0.01
        ax.plot([X[a], X[b]], [Y[a], Y[b]], [Z[a], Z[b]], color=color, lw=2.2, ls="--" if dashed else "-",
                alpha=0.55 if below else 1.0)
    ax.scatter([X[0]], [Y[0]], [Z[0]], color=color, s=30)
    low = int(np.argmin(Z))
    if abs(Z[low] - floor) < 0.03:
        ax.scatter([X[low]], [Y[low]], [floor], color=CONTACT, s=45, depthshade=False)
    ax.set_xlim(cx - 0.8, cx + 0.8); ax.set_ylim(-(cz + 0.8), -(cz - 0.8)); ax.set_zlim(*zlim)
    ax.set_box_aspect((1.6, 1.6, (zlim[1] - zlim[0])))
    ax.view_init(elev=8, azim=-78)
    ax.set_axis_off()


def keyframe_figure():
    jr, dn = load("mixkit_725"), load("dance_reel")
    jst = np.load(R / "mixkit_725_ours_stages.npz")
    clr = jst["clearance"]
    f_contact = int(np.argmin(clr[30:80]) + 30)
    f_peak = int(np.argmax(clr[30:80]) + 30)
    cols = [("mixkit_725", jr, f_contact, "jump rope: contact"), ("mixkit_725", jr, f_peak, "jump rope: flight peak"),
            ("dance_reel", dn, 300, "dance: turn"), ("dance_reel", dn, 474, "dance: kneel")]
    imgs = {n: video_frames(n, [c[2] for c in cols if c[0] == n]) for n in ("mixkit_725", "dance_reel")}
    image = {n: m.load(n)["image"] for n in ("mixkit_725", "dance_reel")}
    rows = [("video", None, None), ("raw", "raw", RAW), ("provided", "provided", PROV), ("ours", "ours", OURS)]
    fig = plt.figure(figsize=(9.6, 8.4))
    for ci, (n, seq, f, title) in enumerate(cols):
        for ri, (rlab, key, col) in enumerate(rows):
            if key is None:
                ax = fig.add_subplot(4, 4, ci + 1)
                pts = image[n][f]
                ax.imshow(crop_person(imgs[n][f], pts[~np.isnan(pts[:, 0])] if not np.isnan(pts).all() else np.array([[0, 0], [1, 1]])))
                ax.axis("off")
                ax.set_title(title, fontsize=9)
            else:
                ax = fig.add_subplot(4, 4, 4 * ri + ci + 1, projection="3d")
                draw3d(ax, seq[key][f], col, dashed=key == "raw", zlim=(-1.0, 0.85) if key == "raw" else (-0.05, 1.8))
                low = seq[key][f][:, 1].min()
                ax.text2D(0.5, 0.02, f"lowest joint {round(low * 100) + 0:+d} cm", transform=ax.transAxes, ha="center",
                          fontsize=9, color=BAD if low < -0.02 else MUTED)
            if ci == 0:
                fig.text(0.015, 0.89 - ri * 0.235, rlab, fontsize=10, weight="bold",
                         color={"video": "#2B2B2B", "raw": RAW, "provided": PROV, "ours": OURS}[rlab], rotation=90, va="center")
    fig.subplots_adjust(left=0.04, right=0.99, top=0.96, bottom=0.01, wspace=0.0, hspace=0.05)
    save(fig, "fig5_keyframes.png")


def gif(name, start=0, n_frames=96, step=1, fps_out=12):
    seq = load(name)
    d = m.load(name)
    frames = range(start, min(start + n_frames, len(seq["ours"])), step)
    vids = video_frames(name, frames)
    fig = plt.figure(figsize=(9.6, 3.2))
    axv = fig.add_subplot(1, 4, 1)
    axs = [fig.add_subplot(1, 4, i, projection="3d") for i in (2, 3, 4)]
    fig.subplots_adjust(left=0.01, right=0.99, top=0.9, bottom=0.02, wspace=0.0)
    keys = [("raw", RAW), ("provided", PROV), ("ours", OURS)]

    def upd(f):
        axv.cla(); axv.axis("off")
        pts = d["image"][f]
        axv.imshow(crop_person(vids[f], pts[~np.isnan(pts[:, 0])]) if not np.isnan(pts).all() else vids[f])
        axv.set_title(f"video  frame {f}", fontsize=9)
        for ax, (k, col) in zip(axs, keys):
            draw3d(ax, seq[k][f], col, dashed=k == "raw")
            lab = k + ("  (frame dropped!)" if seq["dropped"][f] and k != "ours" else "")
            ax.set_title(lab, fontsize=9, color=BAD if "dropped" in lab else col, weight="bold")
        return []

    anim = FuncAnimation(fig, upd, frames=list(frames), blit=False)
    path = m.FIGS / f"compare_{name}.gif"
    anim.save(path, writer=PillowWriter(fps=fps_out), dpi=80)
    plt.close(fig)
    print("saved", path)


if __name__ == "__main__":
    keyframe_figure()
    if "--stills" not in sys.argv:
        gif("mixkit_725", 0, 96, 2, 12)
        gif("dance_reel", 200, 48, 1, 12)
