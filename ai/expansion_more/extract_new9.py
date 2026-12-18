"""
extract_new9.py - Step 3 of adding DO and pronouns (100 -> 109 signs).

1. For every downloaded video of the 9 new signs, runs the SAME extraction as before
   (extract_landmarks.extract_video: fresh MediaPipe Holistic per video, every 2nd frame,
   resampled to 32 frames) and saves expansion_more/landmarks/<video>.npy
   (+ the full-length sequence in expansion_more/landmarks_raw/).
2. Builds expansion_more/dataset_landmarks_109.npz = expansion_100/dataset_landmarks_100.npz
   (read only) + the new videos, keeping every video's official split.

Nothing outside expansion_more/ is written. Safe to stop and re-run.
Usage (from C:\\asl_citizen_download):
    .\\venv\\Scripts\\python.exe expansion_more\\extract_new9.py [--workers 6]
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

NEW_CSV = HERE / "selected_asl_citizen_new9.csv"
NEW_VIDEOS = HERE / "videos"
NEW_LANDMARKS = HERE / "landmarks"
NEW_RAW = HERE / "landmarks_raw"
DATASET_100 = ROOT / "expansion_100" / "dataset_landmarks_100.npz"
DATASET_109 = HERE / "dataset_landmarks_109.npz"
REPORT = HERE / "extraction_report_new9.csv"
STRIDE, LENGTH = 2, 32   # identical to the original extraction defaults


def _work(name):
    os.environ.setdefault("MEDIAPIPE_DISABLE_GPU", "1")
    from extract_landmarks import extract_video          # original function, unchanged
    from landmark_utils import resample_sequence
    frames, ratio = extract_video(NEW_VIDEOS / name, STRIDE)
    np.save(NEW_RAW / (name + ".npy"), frames.astype(np.float32))
    np.save(NEW_LANDMARKS / (name + ".npy"), resample_sequence(frames, LENGTH))
    return name, len(frames), ratio


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = ap.parse_args()
    NEW_LANDMARKS.mkdir(exist_ok=True)
    NEW_RAW.mkdir(exist_ok=True)
    with open(NEW_CSV, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    todo = [r["video_file"] for r in rows
            if (NEW_VIDEOS / r["video_file"]).exists()
            and not ((NEW_LANDMARKS / (r["video_file"] + ".npy")).exists()
                     and (NEW_RAW / (r["video_file"] + ".npy")).exists())]
    print(f"to extract now: {len(todo)}  workers: {args.workers}", flush=True)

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
            if i % 25 == 0 or i == len(todo):
                print(f"[{i}/{len(todo)}] {i / max(1e-6, time.time() - start):.2f} videos/s", flush=True)
    if report:
        new_file = not REPORT.exists()
        with open(REPORT, "a", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            if new_file:
                w.writerow(["video_file", "status", "frames_used", "hands_ratio"])
            w.writerows(report)

    ready = [r for r in rows if (NEW_LANDMARKS / (r["video_file"] + ".npy")).exists()]
    print(f"new videos with landmarks: {len(ready)} of {len(rows)}")

    # ---- combined 109-sign dataset ----
    d = np.load(DATASET_100)
    old_classes = list(d["classes"])
    old_sign = [old_classes[i] for i in d["y"]]
    signs = old_sign + [r["sign"] for r in ready]
    classes = sorted(set(signs))
    assert len(classes) == 109, f"expected 109 signs, got {len(classes)}"
    cid = {c: i for i, c in enumerate(classes)}
    X = np.concatenate([d["X"].astype(np.float32),
                        np.stack([np.load(NEW_LANDMARKS / (r["video_file"] + ".npy")) for r in ready]).astype(np.float32)])
    y = np.array([cid[s] for s in signs], dtype=np.int32)
    split = np.concatenate([d["split"], np.array([r["split"] for r in ready])])
    participant = np.concatenate([d["participant"], np.array([r["participant"] for r in ready])])
    files = np.concatenate([d["files"], np.array([r["video_file"] for r in ready])])
    np.savez(DATASET_109, X=X, y=y, split=split, participant=participant, classes=np.array(classes), files=files)
    print(f"Saved {DATASET_109.name}: X={X.shape}, {len(classes)} signs, "
          f"train={int((split=='train').sum())} val={int((split=='val').sum())} test={int((split=='test').sum())}")


if __name__ == "__main__":
    main()
