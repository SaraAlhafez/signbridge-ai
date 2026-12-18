"""
export_motions.py - Extracts and smooths joint positions for the 25 ASL signs
from the best reference video .npy files in C:\asl_citizen_download\landmarks.

Outputs:
  backend/sign_motions.json
"""

import csv
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
LANDMARKS_DIR = HERE / "landmarks"
REPORT_PATH = HERE / "extraction_report.csv"
OUT_PATH = HERE / "backend" / "sign_motions.json"

# MediaPipe landmark indices
NOSE = 0
LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_ELBOW = 13
RIGHT_ELBOW = 14
LEFT_WRIST = 15
RIGHT_WRIST = 16

POSE_END = 99
LEFT_HAND_END = 162
RIGHT_HAND_END = 225

def smooth_trajectory(coords, window=3):
    """Moving average filter along time axis (T, 3)."""
    T = len(coords)
    smoothed = np.zeros_like(coords)
    for t in range(T):
        start = max(0, t - window // 2)
        end = min(T, t + window // 2 + 1)
        smoothed[t] = np.mean(coords[start:end], axis=0)
    return smoothed

def main():
    rows = list(csv.DictReader(open(REPORT_PATH, encoding="utf-8")))
    # Group by sign and pick video with highest hands_ratio
    best_vids = {}
    for r in rows:
        sign = r["sign"]
        ratio = float(r["hands_ratio"]) if r["hands_ratio"] else 0.0
        if sign not in best_vids or ratio > best_vids[sign]["ratio"]:
            best_vids[sign] = {"video_file": r["video_file"], "ratio": ratio}

    print(f"Extracting motion for {len(best_vids)} signs...")
    all_motions = {}

    for sign, info in sorted(best_vids.items()):
        npy_file = LANDMARKS_DIR / (info["video_file"] + ".npy")
        if not npy_file.exists():
            print(f"Warning: {npy_file.name} not found")
            continue

        raw = np.load(npy_file)  # (32, 225)
        T = raw.shape[0]

        # Extract pose landmarks: (32, 33, 3)
        pose = raw[:, :POSE_END].reshape(T, 33, 3)
        # Extract left hand: (32, 21, 3)
        left_hand = raw[:, POSE_END:LEFT_HAND_END].reshape(T, 21, 3)
        # Extract right hand: (32, 21, 3)
        right_hand = raw[:, LEFT_HAND_END:RIGHT_HAND_END].reshape(T, 21, 3)

        # Smooth the key joints
        frames_data = []
        for t in range(T):
            # In Three.js: X is right, Y is up, Z is forward/out of screen.
            # MediaPipe normalization: X is right, Y is down (so invert Y), Z is depth into screen (so invert Z).
            def to_three(pt):
                return [round(float(pt[0]), 4), round(float(-pt[1]), 4), round(float(-pt[2]), 4)]

            frame_dict = {
                "head": to_three(pose[t, NOSE]),
                "left_shoulder": to_three(pose[t, LEFT_SHOULDER]),
                "right_shoulder": to_three(pose[t, RIGHT_SHOULDER]),
                "left_elbow": to_three(pose[t, LEFT_ELBOW]),
                "right_elbow": to_three(pose[t, RIGHT_ELBOW]),
                "left_wrist": to_three(pose[t, LEFT_WRIST]),
                "right_wrist": to_three(pose[t, RIGHT_WRIST]),
                "left_hand": [to_three(pt) for pt in left_hand[t]],
                "right_hand": [to_three(pt) for pt in right_hand[t]],
            }
            frames_data.append(frame_dict)

        all_motions[sign] = frames_data
        print(f"  {sign:<12}: {len(frames_data)} frames from {info['video_file']} (hands={info['ratio']:.1%})")

    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(all_motions, f)

    size_kb = OUT_PATH.stat().st_size / 1024
    print(f"\nSaved all motions to {OUT_PATH} ({size_kb:.1f} KB)")

if __name__ == "__main__":
    main()
