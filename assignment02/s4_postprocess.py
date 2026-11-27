"""Step 4 - Post-processing (with the parameters chosen in s3_tune.py).

  provided : scripts/p1_2_post_processing.py  create_height_corrected_target()  (per-frame foot = 0, clamp)
             on exactly what the reference loader sees (tracker output, missing frames dropped)
  ours     : 180-degree re-detection -> gap fill -> spike removal -> bone-length fix -> Butterworth
             -> ground from the video-measured clearance of the lowest joint (any joint)

Outputs (results/):
  <name>_raw.npy, <name>_provided.npy, <name>_ours.npy      (T,33,3)
  <name>_provided_unity.csv, <name>_ours_unity.csv          same format as export_unity_csv() in the reference code
  metrics.json   per video: data-only metrics (+ ground-truth errors for the rendered final-project videos)
"""
import json

import numpy as np
import pandas as pd

import motionlib as m


def export_unity_csv(motion, path):
    """Same columns as the reference export_unity_csv(): frame, landmark, x, y, z, visibility."""
    T, J, _ = motion.shape
    df = pd.DataFrame({"frame": np.repeat(np.arange(T), J), "landmark": np.tile(np.arange(J), T),
                       "x": motion[..., 0].ravel(), "y": motion[..., 1].ravel(), "z": motion[..., 2].ravel(),
                       "visibility": 1.0})
    df.to_csv(path, index=False)


def run(name, min_vis=None):
    d = m.load(name)
    fps = d["fps"]
    n_missing = int(np.isnan(d["world_plain"][:, 0, 0]).sum())

    raw, kept = m.provided_input(d["world_plain"])         # what the reference pipeline sees
    pre = raw.copy()
    pre[:, :, 1] -= np.minimum(pre[:, 31, 1], pre[:, 32, 1])[:, None]
    clamped = int((pre[:, :, 1] < 0).sum())                 # values the clamp will flatten to 0
    provided = m.provided_height_correction(raw)
    st = m.ours(d, min_vis=min_vis)

    np.save(m.RESULTS / f"{name}_raw.npy", raw)
    np.save(m.RESULTS / f"{name}_provided.npy", provided)
    np.save(m.RESULTS / f"{name}_ours.npy", st["final"])
    np.savez(m.RESULTS / f"{name}_ours_stages.npz", **{k: v for k, v in st.items()}, kept=kept)
    export_unity_csv(provided, m.RESULTS / f"{name}_provided_unity.csv")
    export_unity_csv(st["final"], m.RESULTS / f"{name}_ours_unity.csv")

    res = {
        "fps": fps, "frames_video": len(d["world"]), "frames_provided": len(raw), "missing": n_missing,
        "rescued_by_180": int(d["rescued"].sum()),
        "still_missing": int(np.isnan(d["world"][:, 0, 0]).sum()),
        "spike_values_replaced": int(st["spike_mask"].sum()),
        "contact_frames_pct": float(st["contact"].mean() * 100),
        "raw": m.metrics(raw, fps, n_missing),
        "provided": m.metrics(provided, fps, n_missing, clamped),
        "ours": m.metrics(st["final"], fps, 0),
    }
    if "gt" in d:
        res["upside_down_frames"] = int(d["inverted"].sum())
        res["gt"] = {"raw": m.gt_metrics(raw, d, kept), "provided": m.gt_metrics(provided, d, kept),
                     "ours": m.gt_metrics(st["final"], d)}
        res["gt_hip"] = ((d["gt"][:, 23, 1] + d["gt"][:, 24, 1]) / 2).tolist()
    return res


if __name__ == "__main__":
    out = {n: run(n) for n in m.VIDEOS}
    # real videos: no ground truth. Long skirt hides the dancer's feet -> keep the visibility gate there
    # (the gate exists for occluded feet; see results/tuning.json for its effect on the acrobatics clips)
    out.update({n: run(n, min_vis=0.5) for n in m.REAL if (m.DATA / f"{n}.npz").exists()})
    out["_params"] = m.PARAMS
    json.dump(out, open(m.RESULTS / "metrics.json", "w"), indent=2)
    for n, r in out.items():
        if n.startswith("_"):
            continue
        print(f"\n== {n}: {r['frames_video']} frames, missing {r['missing']}, rescued {r['rescued_by_180']}")
        if "gt" in r:
            print(f"{'vs ground truth':38s}{'raw':>10s}{'provided':>10s}{'ours':>10s}")
            for k in r["gt"]["raw"]:
                print(f"{k:38s}" + "".join(f"{r['gt'][s][k]:10.1f}" for s in ("raw", "provided", "ours")))
        else:
            for k in r["raw"]:
                print(f"{k:38s}" + "".join(f"{r[s][k]:10.2f}" for s in ("raw", "provided", "ours")))
