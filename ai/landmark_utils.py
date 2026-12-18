"""
landmark_utils.py - Shared helpers that turn MediaPipe results into numbers.

IMPORTANT: the SAME functions must be used for (1) training videos now and
(2) the live webcam later. If they differ, the model sees different numbers
at test time than at training time and its predictions become unreliable.

One frame becomes a vector of 225 numbers:
    33 pose landmarks (body)  x 3 (x, y, z)  =  99
    21 left-hand landmarks    x 3            =  63
    21 right-hand landmarks   x 3            =  63
                                       total = 225
A hand that is not visible in a frame is filled with zeros.

Normalization: every landmark is moved so the middle point between the two
shoulders is (0, 0, 0), and divided by the shoulder width. This way the numbers
do not depend on where the person stands or how far they are from the camera.
"""

import numpy as np

NUM_POSE = 33
NUM_HAND = 21
FEATURES_PER_FRAME = (NUM_POSE + 2 * NUM_HAND) * 3   # 225
LEFT_SHOULDER, RIGHT_SHOULDER = 11, 12                # MediaPipe pose indices


def _landmarks_to_array(landmark_list, count):
    """MediaPipe landmark list -> numpy array (count, 3). None -> zeros."""
    if landmark_list is None:
        return np.zeros((count, 3), dtype=np.float32), False
    points = [[p.x, p.y, p.z] for p in landmark_list.landmark]
    return np.array(points, dtype=np.float32), True


def frame_features(results):
    """
    Convert one MediaPipe Holistic result into a vector of 225 numbers.
    Returns (features, hands_found), where hands_found is True if at least
    one hand was detected in this frame.
    """
    pose, has_pose = _landmarks_to_array(results.pose_landmarks, NUM_POSE)
    left, has_left = _landmarks_to_array(results.left_hand_landmarks, NUM_HAND)
    right, has_right = _landmarks_to_array(results.right_hand_landmarks, NUM_HAND)
    hands_found = has_left or has_right

    empty = np.zeros(FEATURES_PER_FRAME, dtype=np.float32)
    if not has_pose:
        return empty, hands_found                      # cannot normalize without shoulders

    center = (pose[LEFT_SHOULDER] + pose[RIGHT_SHOULDER]) / 2.0
    scale = float(np.linalg.norm(pose[LEFT_SHOULDER][:2] - pose[RIGHT_SHOULDER][:2]))
    if scale < 1e-3:
        return empty, hands_found                      # shoulders overlap: unreliable frame

    def normalize(points, present):
        return (points - center) / scale if present else points   # absent -> stays zeros

    features = np.concatenate([
        normalize(pose, True).ravel(),
        normalize(left, has_left).ravel(),
        normalize(right, has_right).ravel(),
    ]).astype(np.float32)
    return features, hands_found


def resample_sequence(frames, length=32):
    """
    Videos have different numbers of frames. The model needs a fixed length,
    so we pick `length` frames spread evenly over the whole video.
    frames: array (T, 225)  ->  returns array (length, 225)
    """
    frames = np.asarray(frames, dtype=np.float32)
    if len(frames) == 0:
        return np.zeros((length, FEATURES_PER_FRAME), dtype=np.float32)
    indices = np.linspace(0, len(frames) - 1, length).round().astype(int)
    return frames[indices]
