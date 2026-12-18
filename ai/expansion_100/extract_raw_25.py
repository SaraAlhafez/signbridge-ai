"""
extract_raw_25.py - Full-length landmark sequences for the ORIGINAL 25-sign val/test videos,
used only to tune (val) and evaluate (test) continuous recognition.

Reads ../videos (read only) with the original extract_video(); writes
expansion_100/landmarks_raw/<video>.npy. The original landmarks/ folder is not touched.
"""
import csv
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
RAW = HERE / "landmarks_raw"


def _work(name):
    os.environ.setdefault("MEDIAPIPE_DISABLE_GPU", "1")
    from extract_landmarks import extract_video
    frames, _ = extract_video(ROOT / "videos" / name, 2)
    np.save(RAW / (name + ".npy"), frames.astype(np.float32))
    return name


def main():
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    RAW.mkdir(exist_ok=True)
    with open(ROOT / "selected_asl_citizen_25.csv", encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] in ("val", "test")]
    todo = [r["video_file"] for r in rows if not (RAW / (r["video_file"] + ".npy")).exists()]
    print(f"{len(todo)} to extract ({len(rows)} val/test videos)", flush=True)
    t = time.time()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, _ in enumerate(as_completed([pool.submit(_work, n) for n in todo]), 1):
            if i % 50 == 0 or i == len(todo):
                print(f"[{i}/{len(todo)}] {i / (time.time() - t):.2f}/s", flush=True)


if __name__ == "__main__":
    main()
