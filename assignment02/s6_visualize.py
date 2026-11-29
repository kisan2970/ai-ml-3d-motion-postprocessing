"""시각화: fig5_keyframes.png, fig6_real.png, compare_*.gif

실행: python s6_visualize.py [--stills]   (--stills면 GIF는 안 만듦)
"""
import sys

import cv2
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

import motionlib as m
from plotstyle import BAD, INK, MUTED, OURS, PROV, RAW, plt, save

R = m.RESULTS
CONTACT = "#2E8B57"


# 결과 npy 불러오기
def load(name):
    raw = np.load(R / f"{name}_raw.npy")
    kept = np.load(R / f"{name}_ours_stages.npz")["kept"]
    prov = np.load(R / f"{name}_provided.npy")
    ours = np.load(R / f"{name}_ours.npy")
    # raw, 수업 방법은 놓친 프레임이 빠져 있어서 영상 프레임 번호에 맞춰 바로 전 프레임으로 채움
    full = np.searchsorted(kept, np.arange(len(ours)), side="right") - 1
    full = np.clip(full, 0, len(kept) - 1)
    dropped = ~np.isin(np.arange(len(ours)), kept)
    return dict(raw=raw[full], provided=prov[full], ours=ours, dropped=dropped, shown=kept[full])


# 놓친 프레임이면 대신 보여주는 프레임 번호를 글로 표시
def held_note(seq, f):
    return f"no pose → frame {seq['shown'][f]} shown" if seq["dropped"][f] else None


# 패널 바로 아래에 빨간 글씨 (fig.text라서 옆 패널에 가려지지 않음)
def under_label(fig, ax, s, size):
    b = ax.get_position()
    fig.text(b.x0 + b.width / 2, b.y0 - 0.002, s, ha="center", va="top", fontsize=size, color=BAD, weight="bold")


# 영상에서 원하는 프레임만 꺼내기
def video_frames(name, idx):
    vd = m.ROOT / "data" / "raw_videos"
    path = vd / f"{name}.mp4" if (vd / f"{name}.mp4").exists() else vd / f"{name}.avi"
    cap = cv2.VideoCapture(str(path))
    frames, out, want = [], {}, set(int(i) for i in idx)
    while True:                                   # .avi는 건너뛰기(seek)가 정확하지 않아서 처음부터 읽음
        ok, im = cap.read()
        if not ok:
            break
        if len(frames) in want:
            out[len(frames)] = im[..., ::-1]
        frames.append(None)
    return out


# 사람 주변만 정사각형으로 자르기
def crop_person(im, img_pts):
    h, w = im.shape[:2]
    x0, y0 = np.nanmin(img_pts, 0)
    x1, y1 = np.nanmax(img_pts, 0)
    cx, cy, s = (x0 + x1) / 2, (y0 + y1) / 2, max(max(x1 - x0, y1 - y0) * 0.65, 0.22 * h)
    a, b = int(max(cx - s, 0)), int(min(cx + s, w))
    c, d = int(max(cy - s, 0)), int(min(cy + s, h))
    return im[c:d, a:b]


def draw3d(ax, pose, color, floor=0.0, centre=None, shadow=True, dashed=False, zlim=(-1.0, 1.4)):
    """3D 뼈대 하나 그리기 (바닥 격자, 그림자, 바닥에 닿은 관절은 초록 점).

    matplotlib 축: X = x, Y = -z (깊이), Z = y (위).
    """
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


# 그림 5: 영상, 정답, raw, 수업, 개선 방법을 같은 프레임으로 비교
def keyframe_figure():
    cw, bf = load("acro_cartwheel"), load("acro_backflip")
    dcw, dbf = m.load("acro_cartwheel"), m.load("acro_backflip")
    for s, d in ((cw, dcw), (bf, dbf)):
        s["truth"] = m.gt_camera_yaw(d, s["ours"])
    hip = lambda d: (d["gt"][:, 23, 1] + d["gt"][:, 24, 1]) / 2
    inv_cw = np.where(dcw["inverted"])[0]
    f_cw_hands = int(inv_cw[0]) - 4                                   # 손이 바닥에 닿는 순간
    f_cw_inv = int(np.argmin(dcw["head_minus_hip"]))                  # 완전히 뒤집힌 순간
    f_bf_peak = int(np.argmax(hip(dbf)))                              # 백플립 최고점
    f_bf_land = f_bf_peak + int(np.argmin(hip(dbf)[f_bf_peak:]))      # 착지할 때 가장 낮은 순간
    cols = [("acro_cartwheel", cw, f_cw_hands, "cartwheel: hands down"),
            ("acro_cartwheel", cw, f_cw_inv, "cartwheel: upside-down"),
            ("acro_backflip", bf, f_bf_peak, "back flip: peak"), ("acro_backflip", bf, f_bf_land, "back flip: landing")]
    imgs = {n: video_frames(n, [c[2] for c in cols if c[0] == n]) for n in m.VIDEOS}
    image = {n: m.fill_gaps(m.load(n)["image"]) for n in m.VIDEOS}  # 놓친 프레임도 자를 위치를 알도록 보간
    rows = [("video", None, None), ("truth", "truth", INK), ("raw", "raw", RAW), ("provided", "provided", PROV),
            ("improved", "ours", OURS)]
    nr = len(rows)
    fig = plt.figure(figsize=(8.0, 8.5))
    fig.subplots_adjust(left=0.045, right=0.995, top=0.965, bottom=0.03, wspace=0.0, hspace=0.06)
    for ci, (n, seq, f, title) in enumerate(cols):
        for ri, (rlab, key, col) in enumerate(rows):
            if key is None:
                ax = fig.add_subplot(nr, 4, ci + 1)
                pts = image[n][f]
                ax.imshow(crop_person(imgs[n][f], pts[~np.isnan(pts[:, 0])] if not np.isnan(pts).all()
                                      else np.array([[0, 0], [1, 1]])))
                ax.axis("off")
                ax.set_title(title, fontsize=11)
            else:
                ax = fig.add_subplot(nr, 4, 4 * ri + ci + 1, projection="3d")
                p = seq[key][f].copy()
                if key == "truth":                                    # 정답에는 얼굴 관절이 없어서 어깨 위에 머리 점을 찍음
                    p[29], p[30] = p[27], p[28]                       # 뒤꿈치도 없어서 발목으로 대신
                    p = np.where(np.isnan(p), np.nanmean(p[[23, 24]], 0), p)
                    up = p[[11, 12]].mean(0) - p[[23, 24]].mean(0)
                    p[0] = p[[11, 12]].mean(0) + 0.22 * up / np.linalg.norm(up)
                draw3d(ax, p, col, dashed=key == "raw", zlim=(-1.0, 0.85) if key == "raw" else (-0.05, 2.0))
                low = np.nanmin(p[:, 1])
                hh = (p[23, 1] + p[24, 1]) / 2
                txt = f"hip {hh * 100:.0f} cm" if key != "raw" else f"lowest joint {round(low * 100):+d} cm"
                held = held_note(seq, f) if key in ("raw", "provided") else None
                if held:  # 놓친 프레임 표시
                    under_label(fig, ax, held, 9.5)
                ax.text2D(0.5, 0.01, txt, transform=ax.transAxes, ha="center", fontsize=11,
                          color=BAD if low < -0.02 else MUTED)
            if ci == 0:
                fig.text(0.012, 1 - (ri + 0.5) / nr * 0.97, rlab, fontsize=12, weight="bold",
                         color={"video": "#2B2B2B", "truth": INK, "raw": RAW, "provided": PROV, "improved": OURS}[rlab],
                         rotation=90, va="center")
    save(fig, "fig5_keyframes.png")


# 비교 GIF (영상, raw, 수업, 개선)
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
    shown = {"raw": "raw", "provided": "provided", "ours": "improved"}

    def upd(f):
        axv.cla(); axv.axis("off")
        pts = d["image"][f]
        axv.imshow(crop_person(vids[f], pts[~np.isnan(pts[:, 0])]) if not np.isnan(pts).all() else vids[f])
        axv.set_title(f"video  frame {f}", fontsize=9)
        for ax, (k, col) in zip(axs, keys):
            draw3d(ax, seq[k][f], col, dashed=k == "raw")
            lab = shown[k] + (f"  (no detection, frame {seq['shown'][f]})" if seq["dropped"][f] and k != "ours" else "")
            ax.set_title(lab, fontsize=9, color=BAD if "no detection" in lab else col, weight="bold")
        return []

    anim = FuncAnimation(fig, upd, frames=list(frames), blit=False)
    path = m.FIGS / f"compare_{name}.gif"
    anim.save(path, writer=PillowWriter(fps=fps_out), dpi=80)
    plt.close(fig)
    print("saved", path)


def real_figure():
    """그림 6: 실제 영상(HMDB51)에서 가장 뒤집힌 프레임을 영상, raw, 수업, 개선 순으로 비교."""
    names = [n for n in m.REAL if (R / f"{n}_ours.npy").exists()]
    rows = [("video", None, None), ("raw", "raw", RAW), ("provided", "provided", PROV), ("improved", "ours", OURS)]
    fig = plt.figure(figsize=(4.7, 5.5))
    fig.subplots_adjust(left=0.06, right=0.995, top=0.95, bottom=0.03, wspace=0.0, hspace=0.08)
    picks = {}
    for ci, n in enumerate(names):
        seq = load(n)
        o = seq["ours"]
        f = int(np.argmin(o[:, 0, 1] - (o[:, 23, 1] + o[:, 24, 1]) / 2))  # 머리가 골반보다 가장 낮은 프레임
        picks[n] = f
        im = video_frames(n, [f])[f]
        pts = m.fill_gaps(m.load(n)["image"])[f]
        for ri, (rlab, key, col) in enumerate(rows):
            if key is None:
                ax = fig.add_subplot(4, len(names), ci + 1)
                ax.imshow(crop_person(im, pts[~np.isnan(pts[:, 0])]))
                ax.axis("off")
                ax.set_title(m.REAL[n].replace(" (real)", ""), fontsize=10)
                continue
            ax = fig.add_subplot(4, len(names), ri * len(names) + ci + 1, projection="3d")
            p = seq[key][f]
            draw3d(ax, p, col, dashed=key == "raw", zlim=(-1.0, 0.85) if key == "raw" else (-0.05, 2.0))
            low, hip = p[:, 1].min(), (p[23, 1] + p[24, 1]) / 2
            txt = f"lowest joint {round(low * 100):+d} cm" if key == "raw" else f"hip {hip * 100:.0f} cm"
            held = held_note(seq, f) if key in ("raw", "provided") else None
            if held:
                under_label(fig, ax, held, 8)
            ax.text2D(0.5, 0.01, txt, transform=ax.transAxes, ha="center", fontsize=9, color=BAD if low < -0.02 else MUTED)
            if ci == 0:
                fig.text(0.008, 1 - (ri + 0.5) / 4 * 0.97, rlab, fontsize=10.5, weight="bold", color=col, rotation=90, va="center")
        if ci == 0:
            fig.text(0.008, 1 - 0.5 / 4 * 0.97, "video", fontsize=10.5, weight="bold", color=INK, rotation=90, va="center")
    save(fig, "fig6_real.png")
    return picks


if __name__ == "__main__":
    keyframe_figure()
    real_figure()
    if "--stills" not in sys.argv:
        gif("acro_cartwheel", 50, 80, 1, 12)
        gif("acro_backflip", 0, 50, 1, 12)
