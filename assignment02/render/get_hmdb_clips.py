"""HMDB51에서 이 과제에 쓴 실제 영상 3개를 data/raw_videos로 복사.

실행: python render/get_hmdb_clips.py <HMDB51 폴더>
HMDB51: Kuehne et al., ICCV 2011, CC BY 4.0, https://serre.lab.brown.edu/hmdb51.html
"""
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from motionlib import HMDB_FILES  # noqa: E402

src = Path(sys.argv[1])
dst = HERE.parents[1] / "data" / "raw_videos"
dst.mkdir(parents=True, exist_ok=True)
for name, rel in HMDB_FILES.items():
    shutil.copy(src / rel, dst / f"{name}.avi")
    print("copied", rel, "->", f"{name}.avi")
