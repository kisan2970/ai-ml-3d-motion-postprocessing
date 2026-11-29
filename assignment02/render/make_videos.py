"""CMU 모션캡처(BVH)를 받아서 render_bvh.py로 렌더링. 결과는 ../data/raw_videos

실행: python render/make_videos.py [blender.exe 경로]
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

#       이름             CMU 번호  카메라 방향(0 = 정면, 90 = 옆)  마네킹 종류
CLIPS = [("acro_cartwheel", "90_02", 0, 0),    # 보고서 영상
         ("acro_backflip", "87_03", 90, 0),
         ("test_cartwheel_az45", "90_02", 45, 0),   # 다른 평가 영상 (다른 카메라 각도)
         ("test_cartwheel_az90", "90_02", 90, 0),
         ("test_backflip_az0", "87_03", 0, 0),
         ("test_backflip_az45", "87_03", 45, 0),
         ("test_handstand_az0", "89_05", 0, 0),
         ("test_handstand_az45", "89_05", 45, 0),
         ("test_handstand_az90", "89_05", 90, 0),
         ("test_jumpturn_az0", "91_46", 0, 0),
         ("test_jumpturn_az45", "91_46", 45, 0),
         ("test_jumpturn_az90", "91_46", 90, 0),
         ("dev_cartwheel", "49_06", 0, 1),     # DEV 클립 (다른 사람, 다른 동작, 다른 색)
         ("dev_backroll", "90_01", 90, 1),
         ("dev_handstand", "85_05", 90, 1),
         ("dev_jumpturn", "105_60", 0, 1)]

BVH_DIR.mkdir(exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)
# BVH가 없으면 받고, Blender로 렌더링
for name, trial, az, body in CLIPS:
    bvh = BVH_DIR / f"{trial}.bvh"
    if not bvh.exists():
        s, t = trial.split("_")
        urllib.request.urlretrieve(MIRROR.format(s=int(s), t=trial), bvh)
    subprocess.run([BLENDER, "-b", "--factory-startup", "--python", str(HERE / "render_bvh.py"), "--",
                    str(bvh), str(OUT_DIR / f"{name}.mp4"), str(az), str(body), "480"], check=True)
