"""Bonus - interactive 3D comparison in viser (same tool as the reference code, extended).

Four skeletons side by side on one floor: ground truth (black) | raw (grey) | provided (orange) | ours (blue).
GUI: play/pause, frame slider, speed, video picker; joints touching the floor turn green;
joints below the floor turn red.

python s7_viser_compare.py [acro_cartwheel|acro_backflip] [frame]   ->  http://localhost:8080
"""
import sys
import time

import numpy as np
import viser

import motionlib as m

COL = {"truth": (0.17, 0.17, 0.17), "raw": (0.55, 0.55, 0.55), "provided": (0.78, 0.39, 0.10),
       "ours": (0.0, 0.42, 0.72)}
OFFSET = {"truth": -1.95, "raw": -0.65, "provided": 0.65, "ours": 1.95}


def truth_skeleton(g):
    """Motion-capture joints -> drawable 33-joint array (no face / heel joints in the mocap skeleton)."""
    p = g.copy()
    p[:, 29], p[:, 30] = p[:, 27], p[:, 28]
    hip = np.nanmean(p[:, [23, 24]], 1)
    p = np.where(np.isnan(p), hip[:, None], p)
    up = p[:, [11, 12]].mean(1) - hip
    p[:, 0] = p[:, [11, 12]].mean(1) + 0.22 * up / np.linalg.norm(up, axis=1, keepdims=True)
    return p


def load(name):
    kept = np.load(m.RESULTS / f"{name}_ours_stages.npz")["kept"]
    ours = np.load(m.RESULTS / f"{name}_ours.npy")
    idx = np.clip(np.searchsorted(kept, np.arange(len(ours)), side="right") - 1, 0, len(kept) - 1)
    seqs = {k: np.load(m.RESULTS / f"{name}_{k}.npy") for k in ("raw", "provided")}
    seqs = {k: v[idx] for k, v in seqs.items()}
    seqs["ours"] = ours
    d = m.load(name)
    seqs["truth"] = truth_skeleton(m.gt_camera_yaw(d, ours)) if "gt" in d else np.full_like(ours, np.nan)
    for k in seqs:  # centre each skeleton horizontally on its own lane (keep heights untouched)
        c = (seqs[k][:, 23] + seqs[k][:, 24]) / 2
        seqs[k] = seqs[k] - np.stack([c[:, 0], np.zeros(len(c)), c[:, 2]], 1)[:, None] + np.array([OFFSET[k], 0, 0])
    return seqs


def main(name, start_frame=None):
    server = viser.ViserServer()
    server.scene.set_up_direction("+y")
    g = np.arange(-2.4, 2.41, 0.2)
    lines = [[[x, 0, -1], [x, 0, 1]] for x in g] + [[[-2.4, 0, z], [2.4, 0, z]] for z in np.arange(-1, 1.01, 0.2)]
    server.scene.add_line_segments("/floor", np.array(lines), colors=(0.75, 0.82, 0.88), line_width=1.5)
    for k in COL:
        server.scene.add_label(f"/label_{k}", k, position=(OFFSET[k], 1.75, 0))


    state = {"name": name, "seqs": load(name)}
    T = lambda: len(state["seqs"]["ours"])
    gui_video = server.gui.add_dropdown("video", tuple(m.VIDEOS), initial_value=name)
    gui_play = server.gui.add_checkbox("play", start_frame is None)
    gui_speed = server.gui.add_slider("speed", 0.1, 2.0, 0.1, 1.0)
    gui_frame = server.gui.add_slider("frame", 0, T() - 1, 1, start_frame or 0)
    gui_low = server.gui.add_markdown("")
    gui_shot = server.gui.add_button("save screenshot")

    @gui_shot.on_click
    def _(event):
        import imageio.v3 as iio
        img = event.client.get_render(height=900, width=1600)
        path = m.FIGS / f"viser_{gui_video.value}_{int(gui_frame.value)}.png"
        iio.imwrite(path, img)
        print("saved", path, flush=True)

    @gui_video.on_update
    def _(_):
        state["seqs"] = load(gui_video.value)
        gui_frame.max = T() - 1
        gui_frame.value = 0

    handles = {}
    for k in COL:
        handles[k] = (server.scene.add_point_cloud(f"/{k}/joints", np.zeros((33, 3)), colors=COL[k], point_size=0.035),
                      server.scene.add_line_segments(f"/{k}/bones", np.zeros((len(m.DRAW_BONES), 2, 3)), colors=COL[k],
                                                     line_width=4.0))
    print(f"open http://localhost:{server.get_port()}")
    while True:
        f = int(gui_frame.value)
        text = []
        for k, (pts_h, bone_h) in handles.items():
            p = state["seqs"][k][f]
            c = np.tile(np.array(COL[k]), (33, 1))
            c[p[:, 1] < 0.03] = (0.18, 0.55, 0.34)    # contact
            c[p[:, 1] < -0.02] = (0.8, 0.1, 0.1)      # below the floor
            pts_h.points, pts_h.colors = p, c
            bone_h.points = np.array([[p[a], p[b]] for a, b in m.DRAW_BONES])
            text.append(f"**{k}** hip {np.mean(p[[23, 24], 1]) * 100:.0f} cm")
        gui_low.content = " · ".join(text)
        if gui_play.value:
            gui_frame.value = (f + 1) % T()
        time.sleep(1 / (24 * gui_speed.value))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "acro_cartwheel",       # optional 2nd arg: start paused at that frame
         int(sys.argv[2]) if len(sys.argv) > 2 else None)
