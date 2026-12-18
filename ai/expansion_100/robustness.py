"""
robustness.py - How much does a model's accuracy drop under natural variation?

Applies controlled changes to the signer-independent TEST clips (already-extracted
landmarks, 32 frames x 225) and reports accuracy for each:
  rotation   : whole body/hands rotated +-15 degrees in the image plane (tilted camera/hands)
  scale      : 25% closer / further from the camera
  hand_angle : each hand rotated +-25 degrees around its wrist (different hand angle)
  fingers    : finger joints jittered (looser / tighter finger positions)
  low_fps    : only ~8 of every 15 frames captured, then resampled (slow laptop)
  second_hand: the less-visible hand missing in 60% of frames (detector misses it)
Usage: python expansion_100/robustness.py models_100 [models_robust]
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(HERE))

POSE, LH, RH = slice(0, 99), slice(99, 162), slice(162, 225)


def _xy(seq, block):
    return seq[:, block].reshape(len(seq), -1, 3)


def rotate(seq, deg):
    s = seq.copy(); a = np.deg2rad(deg); c, n = np.cos(a), np.sin(a)
    for b in (POSE, LH, RH):
        p = _xy(s, b); present = np.abs(p).sum(2) > 0
        x, y = p[..., 0].copy(), p[..., 1].copy()
        p[..., 0] = np.where(present, c * x - n * y, 0); p[..., 1] = np.where(present, n * x + c * y, 0)
        s[:, b] = p.reshape(len(s), -1)
    return s


def scale(seq, f):
    s = seq.copy()
    s[s != 0] *= f
    return s


def hand_angle(seq, deg, rng):
    s = seq.copy()
    for b in (LH, RH):
        p = _xy(s, b); present = np.abs(p).sum(2).sum(1) > 0
        a = np.deg2rad(deg * rng.choice([-1, 1])); c, n = np.cos(a), np.sin(a)
        w = p[:, :1, :2]
        rel = p[..., :2] - w
        rx = c * rel[..., 0] - n * rel[..., 1]; ry = n * rel[..., 0] + c * rel[..., 1]
        p[..., 0] = np.where(present[:, None], w[..., 0] + rx, 0); p[..., 1] = np.where(present[:, None], w[..., 1] + ry, 0)
        s[:, b] = p.reshape(len(s), -1)
    return s


def fingers(seq, sigma, rng):
    s = seq.copy()
    for b in (LH, RH):
        p = _xy(s, b); present = np.abs(p).sum(2) > 0
        noise = rng.normal(0, sigma, p.shape); noise[:, 0] = 0      # wrist stays
        p[:] = np.where(present[..., None], p + noise, 0)
        s[:, b] = p.reshape(len(s), -1)
    return s


def low_fps(seq, keep, rng):
    idx = np.sort(rng.choice(len(seq), size=max(4, int(len(seq) * keep)), replace=False))
    sub = seq[idx]
    return sub[np.linspace(0, len(sub) - 1, len(seq)).round().astype(int)]


def second_hand(seq, p_missing, rng):
    s = seq.copy()
    lh_n = (np.abs(s[:, LH]).sum(1) > 0).sum(); rh_n = (np.abs(s[:, RH]).sum(1) > 0).sum()
    b = LH if lh_n < rh_n else RH
    drop = rng.random(len(s)) < p_missing
    s[drop, b] = 0
    return s


VARIANTS = {
    "unchanged": lambda x, r: x,
    "rotation +-15deg": lambda x, r: rotate(x, 15 * r.choice([-1, 1])),
    "25% closer": lambda x, r: scale(x, 1.25),
    "25% further": lambda x, r: scale(x, 0.8),
    "hand angle +-25deg": lambda x, r: hand_angle(x, 25, r),
    "finger jitter": lambda x, r: fingers(x, 0.04, r),
    "low fps (8 of 15)": lambda x, r: low_fps(x, 8 / 15, r),
    "second hand missed": lambda x, r: second_hand(x, 0.6, r),
}


def evaluate(model_dir, X, y, classes_data):
    from model_zoo import load_any
    predict, classes = load_any(ROOT / model_dir)
    assert list(classes) == list(classes_data)
    out = {}
    for name, fn in VARIANTS.items():
        rng = np.random.default_rng(0)
        Xv = np.stack([fn(x, rng) for x in X]).astype(np.float32)
        P = predict(Xv)
        out[name] = float((P.argmax(1) == y).mean())
    return out


def main():
    d = np.load(HERE / "dataset_landmarks_100.npz")
    te = d["split"] == "test"
    X, y, classes = d["X"][te], d["y"][te], list(d["classes"])
    results = {m: evaluate(m, X, y, classes) for m in sys.argv[1:] or ["models_100"]}
    names = list(VARIANTS)
    print(f"{'test clips, 100 signs':24}" + "".join(f"{m:>16}" for m in results))
    for n in names:
        print(f"{n:24}" + "".join(f"{results[m][n]:>16.1%}" for m in results))


if __name__ == "__main__":
    main()
