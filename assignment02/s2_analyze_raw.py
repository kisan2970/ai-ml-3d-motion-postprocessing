"""Step 2 - Problem identification on the raw BlazePose output of the final-project videos.

The videos are rendered from motion capture, so every problem can be measured against the true motion.
Figure figures/fig2_problems.png  (4 panels)
  a) what BlazePose sees: upright frame vs upside-down frame (2D landmarks drawn on the video)
  b) cartwheel: per-frame pose error vs ground truth, missing frames, upside-down phase
  c) back flip: true hip height vs raw (hip-centred, no floor) -> no floor, the flight is invisible
  d) cartwheel: limb bone lengths over time vs the true (constant) length
"""
import json

import cv2
import numpy as np

import motionlib as m
from plotstyle import BAD, FLOOR, INK, MUTED, OURS, RAW, plt, save

cw, bf = m.load("acro_cartwheel"), m.load("acro_backflip")
summary = {}


def pose_error(d):
    """Per-frame MPJPE (cm) of the raw tracker output, one rotation for the whole clip (as in gt_metrics)."""
    w = d["world_plain"]
    ok = ~np.isnan(w[:, 0, 0])
    A, B = m._hip_centred(w[ok]), m._hip_centred(d["gt"][ok])
    R = m._kabsch(A.reshape(-1, 3), B.reshape(-1, 3))
    e = np.full(len(w), np.nan)
    e[ok] = np.linalg.norm(A @ R - B, axis=-1).mean(1) * 100
    return e


fig = plt.figure(figsize=(9.6, 5.8))
gs = fig.add_gridspec(2, 2, hspace=0.5, wspace=0.25)

# a) video frames with the detected 2D skeleton --------------------------------------
ax = fig.add_subplot(gs[0, 0])
cap = cv2.VideoCapture(str(m.ROOT / "data" / "raw_videos" / "acro_cartwheel.mp4"))
f_up = 40
inv_idx = np.where(cw["inverted"])[0]
err = pose_error(cw)
f_inv = int(inv_idx[np.nanargmax(err[inv_idx])])          # worst upside-down frame that was still "detected"
tiles = []
for f in (f_up, f_inv):
    cap.set(cv2.CAP_PROP_POS_FRAMES, f)
    _, im = cap.read()
    pts = np.load(m.DATA / "acro_cartwheel.npz")["image"][f]
    for a, b in m.DRAW_BONES:
        if not np.isnan(pts[[a, b]]).any():
            cv2.line(im, tuple(int(v) for v in pts[a]), tuple(int(v) for v in pts[b]), (30, 38, 179), 2, cv2.LINE_AA)
    c = np.nanmean(pts, 0).astype(int)
    y0, x0 = np.clip(c[1] - 150, 0, im.shape[0] - 300), np.clip(c[0] - 150, 0, im.shape[1] - 300)
    tiles.append(im[y0:y0 + 300, x0:x0 + 300, ::-1])
ax.imshow(np.hstack([tiles[0], np.full((300, 8, 3), 255, np.uint8), tiles[1]]))
ax.axis("off")
ax.text(150, 290, f"upright  {err[f_up]:.0f} cm", ha="center", fontsize=8, color=INK,
        bbox=dict(fc="white", ec="none", alpha=0.8, pad=1.5))
ax.text(458, 290, f"upside-down  {err[f_inv]:.0f} cm", ha="center", fontsize=8, color=BAD,
        bbox=dict(fc="white", ec="none", alpha=0.8, pad=1.5))
ax.set_title("a  BlazePose on the cartwheel (red = detected)")
summary["example_frames"] = {"upright": f_up, "upside_down": f_inv}

# b) cartwheel per-frame pose error ----------------------------------------------------
ax = fig.add_subplot(gs[0, 1])
t = np.arange(len(err)) / cw["fps"]
ax.axvspan(t[inv_idx[0]], t[inv_idx[-1]], color=FLOOR, alpha=0.35, lw=0, label="upside-down (ground truth)")
ax.plot(t, err, color=RAW, lw=1.5, ls="--", label="raw pose error")
miss = np.where(np.isnan(cw["world_plain"][:, 0, 0]))[0]
ax.scatter(t[miss], np.full(len(miss), 3), marker="x", color=BAD, s=28, zorder=4, label="no detection")
up, dn = np.nanmean(err[~cw["inverted"]]), np.nanmean(err[cw["inverted"]])
ax.text(t[inv_idx[-1]] + 0.1, dn, f"upside-down\nmean {dn:.0f} cm", fontsize=7.5, color=BAD, va="center")
ax.text(4.75, 30, f"upright mean {up:.0f} cm", fontsize=7.5, color=MUTED)
ax.set_xlim(0, t[-1]); ax.set_ylim(0, 110)
ax.set_xlabel("time (s)"); ax.set_ylabel("MPJPE vs truth (cm)")
ax.legend(loc="upper left", fontsize=7.2, ncol=1)
ax.set_title("b  Cartwheel: pose breaks when upside-down")
summary["cartwheel_pose_err_cm"] = {"upright": float(up), "upside_down": float(dn)}
summary["missing"] = {"acro_cartwheel": miss.tolist(),
                      "acro_backflip": np.where(np.isnan(bf["world_plain"][:, 0, 0]))[0].tolist()}

# c) back flip: no floor, no flight -----------------------------------------------------
ax = fig.add_subplot(gs[1, 0])
t = np.arange(len(bf["gt"])) / bf["fps"]
hip = lambda a: (a[:, 23, 1] + a[:, 24, 1]) / 2
w = bf["world_plain"]
ax.axhline(0, color=FLOOR, lw=3, zorder=0)
ax.plot(t, hip(bf["gt"]) * 100, color=INK, lw=1.6, label="true hip height")
ax.plot(t, np.nanmin(bf["gt"][:, m.GT_J, 1], 1) * 100, color=INK, lw=1.0, ls=":", label="true lowest joint")
ax.plot(t, hip(w) * 100, color=RAW, lw=1.8, ls="--", label="raw hip (always 0)")
ax.plot(t, np.nanmin(w[:, :, 1], 1) * 100, color=RAW, lw=1.0, ls=":", label="raw lowest joint")
ax.set_xlabel("time (s)"); ax.set_ylabel("height (cm)")
ax.set_ylim(-110, 150)
ax.legend(loc="lower left", fontsize=7.2, ncol=2)
ax.set_title("c  Back flip: no floor, the flight is invisible")
summary["backflip_true_hip_range_cm"] = float(np.ptp(hip(bf["gt"])) * 100)
summary["backflip_raw_hip_range_cm"] = float(np.nanmax(hip(w)) * 100 - np.nanmin(hip(w)) * 100)
summary["raw_lowest_joint_cm"] = {n: float(-np.nanmedian(np.nanmin(d["world_plain"][:, :, 1], 1)) * 100)
                                  for n, d in (("acro_cartwheel", cw), ("acro_backflip", bf))}

# d) cartwheel bone lengths vs truth ---------------------------------------------------
ax = fig.add_subplot(gs[1, 1])
w, g = cw["world_plain"], cw["gt"]
t = np.arange(len(w)) / cw["fps"]
names = {(25, 27): "left shin", (13, 15): "left forearm", (11, 13): "left upper arm"}
cols = ["#006CB8", "#C8641A", "#5B8C3A"]
for (p, c), col in zip(names, cols):
    L = np.linalg.norm(w[:, c] - w[:, p], axis=1) * 100
    Lg = np.nanmedian(np.linalg.norm(g[:, c] - g[:, p], axis=1)) * 100
    ax.plot(t, L, color=col, lw=1.1, label=names[(p, c)])
    ax.axhline(Lg, color=col, lw=0.9, ls=":")
ax.text(t[-1], 50, "dotted = true length", ha="right", fontsize=7.5, color=MUTED)
ax.set_xlim(0, t[-1]); ax.set_ylim(0, 75)
ax.set_xlabel("time (s)"); ax.set_ylabel("bone length (cm)")
ax.legend(loc="upper left", fontsize=7.2, ncol=3)
ax.set_title(f"d  Cartwheel: bone lengths drift (CV {m.bone_cv(w):.1f} %)")
summary["bone_cv_raw"] = {n: m.bone_cv(d["world_plain"]) for n, d in (("acro_cartwheel", cw), ("acro_backflip", bf))}
summary["shin_cm"] = {"raw_median": float(np.nanmedian(np.linalg.norm(w[:, 27] - w[:, 25], axis=1)) * 100),
                      "true": float(np.nanmedian(np.linalg.norm(g[:, 27] - g[:, 25], axis=1)) * 100)}
# real-video check (no ground truth): jump-rope hip bounce measured in the image
if (m.DATA / "mixkit_725.npz").exists():
    jr = m.load("mixkit_725")
    root_video, _ = m.root_height_from_image(jr["image"], jr["world"], jr["fps"])
    summary["jr_hip_range_video_cm"] = float((np.percentile(root_video, 98) - np.percentile(root_video, 2)) * 100)

save(fig, "fig2_problems.png")
json.dump(summary, open(m.RESULTS / "problems.json", "w"), indent=2)
print(json.dumps(summary, indent=1))
