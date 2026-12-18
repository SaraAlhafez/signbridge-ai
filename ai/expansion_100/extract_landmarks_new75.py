"""
extract_landmarks_new75.py - Step 4 of the 100-sign expansion.

1. For every downloaded video of the 75 new signs, runs the SAME extraction as the
   original pipeline (extract_landmarks.extract_video: fresh MediaPipe Holistic per video,
   every 2nd frame, landmark_utils.frame_features, resampled to 32 frames) and saves
   expansion_100/landmarks/<video>.npy.
2. Builds expansion_100/dataset_landmarks_100.npz from the ORIGINAL 25-sign landmark files
   (read only, ../landmarks) plus the new ones, keeping every video's official split.

Nothing in the original folders is written. Safe to stop and re-run: finished videos are
skipped, and videos that are not downloaded yet are simply left for the next run.

Usage (from C:\\asl_citizen_download):
    .\\venv\\Scripts\\python.exe expansion_100\\extract_landmarks_new75.py [--workers 6]
"""
import argparse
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

NEW_CSV = HERE / "selected_asl_citizen_new75.csv"
OLD_CSV = ROOT / "selected_asl_citizen_25.csv"
NEW_VIDEOS = HERE / "videos"
NEW_LANDMARKS = HERE / "landmarks"
NEW_RAW = HERE / "landmarks_raw"
OLD_LANDMARKS = ROOT / "landmarks"
DATASET_100 = HERE / "dataset_landmarks_100.npz"
REPORT = HERE / "extraction_report_new75.csv"
STRIDE, LENGTH = 2, 32   # identical to the original extraction defaults


def _work(name):
    os.environ.setdefault("MEDIAPIPE_DISABLE_GPU", "1")
    from extract_landmarks import extract_video          # original function, unchanged
    from landmark_utils import resample_sequence
    frames, ratio = extract_video(NEW_VIDEOS / name, STRIDE)
    # Full-length sequence (every 2nd frame) for continuous-recognition experiments
    np.save(NEW_RAW / (name + ".npy"), frames.astype(np.float32))
    np.save(NEW_LANDMARKS / (name + ".npy"), resample_sequence(frames, LENGTH))
    return name, len(frames), ratio


def read_rows(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = ap.parse_args()

    NEW_LANDMARKS.mkdir(exist_ok=True)
    NEW_RAW.mkdir(exist_ok=True)
    new_rows = read_rows(NEW_CSV)
    todo = [r["video_file"] for r in new_rows
            if (NEW_VIDEOS / r["video_file"]).exists()
            and not ((NEW_LANDMARKS / (r["video_file"] + ".npy")).exists()
                     and (NEW_RAW / (r["video_file"] + ".npy")).exists())]
    waiting = sum(1 for r in new_rows if not (NEW_VIDEOS / r["video_file"]).exists())
    print(f"to extract now: {len(todo)}  not downloaded yet: {waiting}  workers: {args.workers}", flush=True)

    report, start = [], time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(_work, n): n for n in todo}
        for i, fut in enumerate(as_completed(futures), 1):
            name = futures[fut]
            try:
                _, used, ratio = fut.result()
                report.append([name, "ok", used, round(ratio, 3)])
            except Exception as exc:
                report.append([name, f"error: {exc}"[:120], 0, 0.0])
            if i % 50 == 0 or i == len(todo):
                rate = i / max(1e-6, time.time() - start)
                print(f"[{i}/{len(todo)}] {rate:.2f} videos/s", flush=True)

    if report:
        new_file = not REPORT.exists()
        with open(REPORT, "a", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            if new_file:
                w.writerow(["video_file", "status", "frames_used", "hands_ratio"])
            w.writerows(report)

    # ---- Build the combined 100-sign dataset (only when every video is ready) ----
    old_rows = read_rows(OLD_CSV)
    missing = [r["video_file"] for r in new_rows if not (NEW_LANDMARKS / (r["video_file"] + ".npy")).exists()]
    if missing:
        print(f"{len(missing)} new videos still without landmarks; run again after the download finishes.")
        return

    entries = [(r, OLD_LANDMARKS / (r["video_file"] + ".npy")) for r in old_rows] + \
              [(r, NEW_LANDMARKS / (r["video_file"] + ".npy")) for r in new_rows]
    entries = [(r, p) for r, p in entries if p.exists()]
    classes = sorted({r["sign"] for r, _ in entries})
    assert len(classes) == 100, f"expected 100 signs, got {len(classes)}"
    cid = {c: i for i, c in enumerate(classes)}
    X = np.stack([np.load(p) for _, p in entries]).astype(np.float32)
    y = np.array([cid[r["sign"]] for r, _ in entries], dtype=np.int32)
    split = np.array([r["split"] for r, _ in entries])
    participant = np.array([r["participant"] for r, _ in entries])
    files = np.array([r["video_file"] for r, _ in entries])
    np.savez(DATASET_100, X=X, y=y, split=split, participant=participant, classes=np.array(classes), files=files)
    print(f"Saved {DATASET_100.name}: X={X.shape}, {len(classes)} signs, "
          f"train={int((split=='train').sum())} val={int((split=='val').sum())} test={int((split=='test').sum())}")


if __name__ == "__main__":
    main()
