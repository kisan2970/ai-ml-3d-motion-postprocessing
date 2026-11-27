"""Step 1 - Data Acquisition.

Same BlazePose setup as the reference code (scripts/p1_create_raw_keypoints.py),
but it keeps everything the reference code throws away:
  * world landmarks (x, -y, z) in metres, hip-centred      -> same as reference
  * image landmarks (x, y) in pixels                        -> used to recover the root height
  * per-joint visibility                                    -> used for outlier detection
  * frames where no person was detected (kept as NaN)       -> reference code silently drops them
and adds, for the acrobatics videos of the final project:
  * a 180-degree re-detection pass: every frame the tracker missed is rotated by 180 deg and detected again
    (BlazePose is trained on mostly upright people, so it loses upside-down bodies). The result is rotated
    back and stored separately (world_rot / image_rot / rescued), so 'raw' stays exactly what MediaPipe gives.
  * ground truth: the videos are rendered from CMU motion capture (final_action/render/render_bvh.py),
    so the true 3D joints of every frame are known (gt_zup, metres, z up, floor_z).

Usage:  python s1_extract.py            (all videos in data/raw_videos)
        python s1_extract.py acro_cartwheel
Output: assignment02/data/<name>.npz
"""
import json
import sys
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

HERE = Path(__file__).resolve().parent
VIDEO_DIR = HERE.parent / "data" / "raw_videos"
OUT_DIR = HERE / "data"
OUT_DIR.mkdir(exist_ok=True)


def to_arrays(res, w, h):
    world = [[l.x, -l.y, l.z] for l in res.pose_world_landmarks.landmark]        # y flipped (up = +)
    image = [[l.x * w, l.y * h] for l in res.pose_landmarks.landmark]
    vis = [l.visibility for l in res.pose_world_landmarks.landmark]
    return np.array(world), np.array(image), np.array(vis)


def extract(video: Path):
    pose = mp.solutions.pose.Pose(static_image_mode=False, model_complexity=2, smooth_landmarks=True,
                                  enable_segmentation=False, min_detection_confidence=0.5,
                                  min_tracking_confidence=0.5)
    still = mp.solutions.pose.Pose(static_image_mode=True, model_complexity=2)   # for the 180-degree pass
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    w, h = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    world, image, vis = [], [], []
    world_r, image_r, vis_r, rescued = [], [], [], []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        res = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if res.pose_world_landmarks:
            a = to_arrays(res, w, h)
        else:  # keep the slot -> the time axis stays correct
            a = (np.full((33, 3), np.nan), np.full((33, 2), np.nan), np.zeros(33))
        for lst, v in zip((world, image, vis), a):
            lst.append(v)
        r = None
        if not res.pose_world_landmarks:
            rr = still.process(cv2.cvtColor(cv2.rotate(frame, cv2.ROTATE_180), cv2.COLOR_BGR2RGB))
            if rr.pose_world_landmarks:
                wo, im, vi = to_arrays(rr, w, h)
                wo[:, :2] *= -1                                   # undo the 180-degree roll about the camera axis
                im = np.array([w, h]) - im
                r = (wo, im, vi)
        rescued.append(r is not None)
        for lst, v in zip((world_r, image_r, vis_r), r or a):
            lst.append(v)
    cap.release()
    pose.close()
    still.close()
    arr = lambda x: np.asarray(x, dtype=np.float64)
    out = dict(world=arr(world), image=arr(image), vis=arr(vis), fps=fps, size=np.array([w, h]),
               world_rot=arr(world_r), image_rot=arr(image_r), vis_rot=arr(vis_r), rescued=np.array(rescued))
    meta = video.with_suffix(".json")
    if meta.exists():                                             # rendered video -> ground truth
        m = json.load(open(meta))
        gt = np.full((len(m["gt_world_zup"]), 33, 3), np.nan)
        for t, fr in enumerate(m["gt_world_zup"]):
            for j, p in fr.items():
                gt[t, int(j)] = p
        n = min(len(gt), len(out["world"]))
        out.update(gt_zup=gt[:n], floor_z=m["floor_z"], head_minus_hip=np.array(m["head_minus_hip"][:n]),
                   body_lowest_z=np.array(m["body_lowest_z"][:n]))
    np.savez(OUT_DIR / f"{video.stem}.npz", **out)
    missing = np.isnan(out["world"][:, 0, 0])
    print(f"{video.stem}: {len(missing)} frames @ {fps:.2f} fps, missing {missing.sum()}, "
          f"rescued by the 180-degree pass {int(np.sum(rescued))}, still missing {int(np.isnan(out['world_rot'][:, 0, 0]).sum())}")


if __name__ == "__main__":
    names = sys.argv[1:] or [p.stem for p in sorted(VIDEO_DIR.glob("*.mp4"))]
    for n in names:
        extract(VIDEO_DIR / f"{n}.mp4")
