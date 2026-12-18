"""
extract_landmarks.py - Turns every downloaded video into landmark numbers.

For each video in videos/ (listed in selected_asl_citizen_25.csv):
  1. Read the frames with OpenCV.
  2. Run MediaPipe Holistic on the frames (body + both hands).
  3. Convert each frame to 225 numbers (see landmark_utils.py).
  4. Resample to 32 frames and save landmarks/<video>.npy
Finally it builds ONE file, dataset_landmarks.npz, with everything needed for training:
    X (videos, 32, 225), y (class id), split (train/val/test), participant, classes.
It also writes extraction_report.csv so we can see which videos had no hands detected.

Run it from the folder that contains the "videos" folder:
    python extract_landmarks.py --limit 5     # quick test on 5 videos
    python extract_landmarks.py               # everything (can take 30-90 minutes)
You can stop it (Ctrl + C) and start again: finished videos are skipped.
"""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
import mediapipe as mp

from landmark_utils import frame_features, resample_sequence

HERE = Path(__file__).resolve().parent
CSV_PATH = HERE / "selected_asl_citizen_25.csv"
VIDEO_DIR = HERE / "videos"
OUT_DIR = HERE / "landmarks"
DATASET_PATH = HERE / "dataset_landmarks.npz"
REPORT_PATH = HERE / "extraction_report.csv"


def extract_video(video_path, stride):
    """Return (frames array (T, 225), fraction of used frames where a hand was found)."""
    capture = cv2.VideoCapture(str(video_path))
    features, hand_flags = [], []
    frame_number = 0
    # A fresh Holistic per video, so tracking from the previous video is not reused.
    with mp.solutions.holistic.Holistic(
        static_image_mode=False, model_complexity=1, smooth_landmarks=True
    ) as holistic:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if frame_number % stride == 0:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)   # MediaPipe expects RGB
                vector, hands_found = frame_features(holistic.process(rgb))
                features.append(vector)
                hand_flags.append(hands_found)
            frame_number += 1
    capture.release()
    ratio = float(np.mean(hand_flags)) if hand_flags else 0.0
    return np.array(features, dtype=np.float32), ratio


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stride", type=int, default=2, help="use every Nth frame (2 = faster)")
    parser.add_argument("--length", type=int, default=32, help="frames per video after resampling")
    parser.add_argument("--limit", type=int, default=0, help="only process N videos (test)")
    args = parser.parse_args()

    with open(CSV_PATH, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if args.limit:
        rows = rows[: args.limit]

    OUT_DIR.mkdir(exist_ok=True)
    report = []

    for number, row in enumerate(rows, start=1):
        name = row["video_file"]
        video_path = VIDEO_DIR / name
        npy_path = OUT_DIR / (name + ".npy")

        if not video_path.exists():
            report.append([row["sign"], row["split"], name, "missing video", 0, 0.0])
            print(f"[{number}/{len(rows)}] {row['sign']:10} missing video")
            continue

        if npy_path.exists():
            status, frames_used, ratio = "ok (already done)", "", ""
        else:
            frames, ratio = extract_video(video_path, args.stride)
            np.save(npy_path, resample_sequence(frames, args.length))
            status, frames_used = "ok", len(frames)
        print(f"[{number}/{len(rows)}] {row['sign']:10} {status} hands_ratio={ratio}")
        report.append([row["sign"], row["split"], name, status, frames_used, ratio])

    with open(REPORT_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["sign", "split", "video_file", "status", "frames_used", "hands_ratio"])
        writer.writerows(report)

    # ---- Build the single training file from all saved .npy files ----
    classes = sorted({r["sign"] for r in rows})
    class_id = {sign: i for i, sign in enumerate(classes)}
    X, y, split, participant = [], [], [], []
    for row in rows:
        npy_path = OUT_DIR / (row["video_file"] + ".npy")
        if npy_path.exists():
            X.append(np.load(npy_path))
            y.append(class_id[row["sign"]])
            split.append(row["split"])
            participant.append(row["participant"])
    if X:
        np.savez(DATASET_PATH, X=np.array(X), y=np.array(y), split=np.array(split),
                 participant=np.array(participant), classes=np.array(classes))
        print(f"\nSaved {DATASET_PATH.name}: {len(X)} videos, {len(classes)} signs")
    print(f"Report saved to {REPORT_PATH.name}. Send me the last lines and the report.")


if __name__ == "__main__":
    main()
