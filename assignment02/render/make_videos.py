"""Re-create the rendered final-project videos (and their ground truth) from CMU motion capture.

python render/make_videos.py [path\\to\\blender.exe]
  1. downloads the BVH files (CMU Graphics Lab Motion Capture Database, BVH conversion mirror)
  2. renders every clip with Blender (render_bvh.py) -> ../data/raw_videos/<name>.mp4 + <name>.json (ground truth)
The CMU data is free for research / education; the BVH files and videos are not redistributed in this repo.
"""
import subprocess
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
BVH_DIR = HERE / "bvh"
OUT_DIR = HERE.parents[1] / "data" / "raw_videos"
MIRROR = "https://raw.githubusercontent.com/sfd158/cmu-mocap/master/data/{s:03d}/{t}.bvh"
BLENDER = sys.argv[1] if len(sys.argv) > 1 else r"C:\Program Files\Blender Foundation\Blender 5.1\blender.exe"

#        name             CMU trial  azimuth (0 = front, 90 = side)  mannequin
CLIPS = [("acro_cartwheel", "90_02", 0, 0),    # report videos
         ("acro_backflip", "87_03", 90, 0),
         ("dev_cartwheel", "49_06", 0, 1),     # DEV clips: parameter choice only (other subjects / tricks / colours)
         ("dev_backroll", "90_01", 90, 1),
         ("dev_handstand", "85_05", 90, 1),
         ("dev_jumpturn", "105_60", 0, 1)]

BVH_DIR.mkdir(exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)
for name, trial, az, body in CLIPS:
    bvh = BVH_DIR / f"{trial}.bvh"
    if not bvh.exists():
        s, t = trial.split("_")
        urllib.request.urlretrieve(MIRROR.format(s=int(s), t=trial), bvh)
    subprocess.run([BLENDER, "-b", "--factory-startup", "--python", str(HERE / "render_bvh.py"), "--",
                    str(bvh), str(OUT_DIR / f"{name}.mp4"), str(az), str(body), "480"], check=True)
