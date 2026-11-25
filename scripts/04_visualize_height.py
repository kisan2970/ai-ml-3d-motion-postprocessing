# scripts/04_visualize_height.py
# 강의 Week 9, 54쪽: viser 로 결과 확인. 왼쪽 = Raw, 오른쪽 = MLP 가 보정한 결과
# 실행 후 브라우저에서 http://localhost:8080  (Ctrl+C 로 종료)

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from utils.viser_test import PoseViser

BASE = "mixkit_725"

raw = np.load(ROOT / "data" / "processed" / f"{BASE}_raw.npy")
pred = np.load(ROOT / "data" / "output" / f"{BASE}_pred.npy")
# 정답과 비교하려면: pred 대신 np.load(ROOT / "data" / "processed" / f"{BASE}_target.npy")

vis = PoseViser(fps=24)
vis.play_two_sequences(raw, pred)
