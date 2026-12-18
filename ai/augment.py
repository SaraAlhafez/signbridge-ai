"""
augment.py – Data augmentation for the GRU sign-language model.

We have only ~15 training videos per sign (372 total), which is very small.
Augmentation creates realistic extra training samples from each video.

Techniques used:
  1. Left-right mirror: flip the x-coordinates so a right-hand sign looks
     like it's done by a left-hand signer. This doubles training data.
  2. Gaussian noise: add tiny random jitter to landmarks (σ=0.01).
     The model learns to tolerate small positioning errors.
  3. Time-warp: randomly speed up or slow down the sequence (scale ±20%).
     Signers naturally vary their speed.

IMPORTANT: augmentation is applied ONLY to training data.
           Validation and test data are NEVER augmented.
"""

import numpy as np

# MediaPipe Holistic layout in our 225-feature vector:
#   indices 0..98   = pose (33 landmarks × 3)
#   indices 99..161 = left hand (21 × 3)
#   indices 162..224 = right hand (21 × 3)
POSE_END = 99
LEFT_END = 162
RIGHT_END = 225

# Within each landmark the x-coordinate is first (index 0), y is 1, z is 2
X_STRIDE = 3   # every 3rd value starting at 0 is an x-coordinate


def _mirror_x(seq):
    """
    Flip left-right: negate all x-coordinates.
    Also swap the left-hand and right-hand blocks so the anatomy stays correct
    (what was the right hand becomes the left hand and vice-versa).

    seq: array (T, 225) → returns array (T, 225)
    """
    s = seq.copy()
    # Negate all x-values in the entire vector
    s[:, 0:POSE_END:X_STRIDE] *= -1          # pose x-coords
    s[:, POSE_END:LEFT_END:X_STRIDE] *= -1   # left-hand x-coords
    s[:, LEFT_END:RIGHT_END:X_STRIDE] *= -1  # right-hand x-coords
    # Swap left and right hand blocks
    left_block  = s[:, POSE_END:LEFT_END].copy()
    right_block = s[:, LEFT_END:RIGHT_END].copy()
    s[:, POSE_END:LEFT_END]  = right_block
    s[:, LEFT_END:RIGHT_END] = left_block
    return s


def _add_noise(seq, sigma=0.01, rng=None):
    """Add small Gaussian noise to every landmark value."""
    if rng is None:
        rng = np.random.default_rng()
    noise = rng.normal(0, sigma, size=seq.shape).astype(np.float32)
    return (seq + noise).astype(np.float32)


def _time_warp(seq, scale_range=(0.8, 1.2), rng=None):
    """
    Randomly expand or compress the sequence in time.
    We pick a random length between 80% and 120% of 32, then resample back to 32.
    """
    if rng is None:
        rng = np.random.default_rng()
    T = len(seq)
    new_T = int(T * rng.uniform(*scale_range))
    new_T = max(2, new_T)
    # Resample to new_T frames
    old_indices = np.linspace(0, T - 1, new_T)
    # Interpolate each feature dimension
    new_seq = np.array([
        np.interp(old_indices, np.arange(T), seq[:, feat])
        for feat in range(seq.shape[1])
    ], dtype=np.float32).T  # (new_T, 225)
    # Resample back to original length T
    final_indices = np.linspace(0, new_T - 1, T).round().astype(int)
    return new_seq[final_indices]


def augment_training_set(X_train, y_train, seed=42):
    """
    Apply augmentation to the training set only.

    Strategy:
      - Mirror every sample → doubles the dataset
      - Add noise to every original sample → adds another copy
      - Time-warp every original sample → adds another copy
    Net result: 4× the original training size.

    X_train: array (N, 32, 225)
    y_train: array (N,)
    Returns: X_aug (4N, 32, 225), y_aug (4N,)
    """
    rng = np.random.default_rng(seed)
    originals   = [(X_train, y_train, "original")]

    # Mirror
    X_mirror = np.array([_mirror_x(x) for x in X_train], dtype=np.float32)
    originals.append((X_mirror, y_train, "mirror"))

    # Noise
    X_noise = np.array([_add_noise(x, rng=rng) for x in X_train], dtype=np.float32)
    originals.append((X_noise, y_train, "noise"))

    # Time-warp
    X_warp = np.array([_time_warp(x, rng=rng) for x in X_train], dtype=np.float32)
    originals.append((X_warp, y_train, "warp"))

    X_all = np.concatenate([t[0] for t in originals], axis=0)
    y_all = np.concatenate([t[1] for t in originals], axis=0)

    # Shuffle so the model doesn't see all originals then all mirrors
    idx = rng.permutation(len(X_all))
    return X_all[idx], y_all[idx]


if __name__ == "__main__":
    # Quick self-test: verify shapes are correct
    rng = np.random.default_rng(0)
    X_fake = rng.random((10, 32, 225)).astype(np.float32)
    y_fake = np.arange(10)
    X_aug, y_aug = augment_training_set(X_fake, y_fake)
    assert X_aug.shape == (40, 32, 225), f"Expected (40,32,225), got {X_aug.shape}"
    assert y_aug.shape == (40,)

    # Test mirror: x-coords are negated
    sample = np.zeros((1, 32, 225), dtype=np.float32)
    sample[0, :, 0] = 1.0   # first pose x = 1
    mirrored = _mirror_x(sample[0])
    assert mirrored[0, 0] == -1.0, "Mirror x should negate"

    print("augment.py self-test PASSED")
    print(f"  Input:  X={X_fake.shape}, y={y_fake.shape}")
    print(f"  Output: X={X_aug.shape}, y={y_aug.shape}  (4× augmentation)")
