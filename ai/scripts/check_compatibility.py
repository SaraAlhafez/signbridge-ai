import os, json, argparse, sys
import numpy as np
import cv2
import mediapipe as mp

# Helper: load video and extract 32 frames of MediaPipe hand landmarks (225 features)

def extract_features(video_path, target_frames=32):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None
    mp_hands = mp.solutions.hands
    hand_process = mp_hands.Hands(static_image_mode=False,
                                 max_num_hands=1,
                                 min_detection_confidence=0.5,
                                 min_tracking_confidence=0.5)
    features = []
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, total_frames // target_frames)
    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % step == 0:
            img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = hand_process.process(img_rgb)
            if result.multi_hand_landmarks:
                lm = result.multi_hand_landmarks[0]
                arr = []
                for pt in lm.landmark:
                    arr.extend([pt.x, pt.y, pt.z])
                features.append(arr)
            else:
                # Use zeros if detection fails
                features.append([0.0] * 63)
        frame_idx += 1
        if len(features) >= target_frames:
            break
    cap.release()
    hand_process.close()
    if len(features) != target_frames:
        return None
    return np.array(features, dtype=np.float32)

def main():
    parser = argparse.ArgumentParser(description='Check video compatibility with 32x225 MediaPipe format')
    parser.add_argument('--data_root', required=True, help='Root folder containing class sub‑folders with .mp4 videos')
    parser.add_argument('--output', required=True, help='Path to write JSON report')
    args = parser.parse_args()

    report = {}
    for class_dir in sorted(os.listdir(args.data_root)):
        class_path = os.path.join(args.data_root, class_dir)
        if not os.path.isdir(class_path):
            continue
        good_videos = []
        for fname in os.listdir(class_path):
            if not fname.lower().endswith('.mp4'):
                continue
            video_path = os.path.join(class_path, fname)
            feats = extract_features(video_path)
            if feats is not None:
                good_videos.append(fname)
        if good_videos:
            report[class_dir] = good_videos
    # Save report
    with open(args.output, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f'Compatibility report written to {args.output}')

if __name__ == '__main__':
    main()
