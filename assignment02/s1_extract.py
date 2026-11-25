"""Step 1 - Data Acquisition.

Same BlazePose setup as the reference code (scripts/p1_create_raw_keypoints.py),
but it keeps everything the reference code throws away:
  * world landmarks (x, -y, z) in metres, hip-centred      -> same as reference
  * image landmarks (x, y) in pixels                        -> used to recover the root height
  * per-joint visibility                                    -> used for outlier detection
  * frames where no person was detected (kept as NaN)       -> reference code silently drops them

Usage:  python s1_extract.py            (all videos in data/raw_videos)
        python s1_extract.py dance_reel
Output: assignment02/data/<name>.npz
"""
import sys
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

HERE = Path(__file__).resolve().parent
VIDEO_DIR = HERE.parent / "data" / "raw_videos"
OUT_DIR = HERE / "data"
OUT_DIR.mkdir(exist_ok=True)


def extract(video: Path):
    pose = mp.solutions.pose.Pose(static_image_mode=False, model_complexity=2, smooth_landmarks=True,
                                  enable_segmentation=False, min_detection_confidence=0.5,
                                  min_tracking_confidence=0.5)
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    w, h = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    world, image, vis = [], [], []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        res = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if res.pose_world_landmarks:
            world.append([[l.x, -l.y, l.z] for l in res.pose_world_landmarks.landmark])  # y flipped (up = +)
            image.append([[l.x * w, l.y * h] for l in res.pose_landmarks.landmark])
            vis.append([l.visibility for l in res.pose_world_landmarks.landmark])
        else:  # keep the slot -> the time axis stays correct
            world.append(np.full((33, 3), np.nan))
            image.append(np.full((33, 2), np.nan))
            vis.append(np.zeros(33))
    cap.release()
    pose.close()
    world, image, vis = (np.asarray(a, dtype=np.float64) for a in (world, image, vis))
    out = OUT_DIR / f"{video.stem}.npz"
    np.savez(out, world=world, image=image, vis=vis, fps=fps, size=np.array([w, h]))
    missing = np.isnan(world[:, 0, 0])
    print(f"{video.stem}: {len(world)} frames @ {fps:.2f} fps, missing {missing.sum()} -> {np.where(missing)[0].tolist()}")
    return out


if __name__ == "__main__":
    names = sys.argv[1:] or [p.stem for p in sorted(VIDEO_DIR.glob("*.mp4"))]
    for n in names:
        extract(VIDEO_DIR / f"{n}.mp4")
