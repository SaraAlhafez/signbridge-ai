"""
sign_profiles.py - Data-driven coaching for Teacher Mode.

For every sign, measures how the ASL Citizen TRAINING signers actually perform it:
  height       : median height of the moving (dominant) hand, in shoulder widths below the
                 shoulder line (+ = lower)
  open_dom     : openness of the moving hand (fingertip distance / hand size; fist ~1, flat ~2)
  open_other   : openness of the other hand when both hands are visible
  both         : share of frames where both hands are visible
  v_range      : vertical size of the movement
  lift         : how far the moving hand rises from where it starts (negative = upward)
  gap          : distance between the two hands
and stores the 10th / 50th / 90th percentile per sign in models_robust_109/sign_profiles.json.
(Copy of expansion_100/sign_profiles.py for the 109-sign model; only the paths differ.)

coaching_tips(raw32, sign, profiles) compares one attempt with that range and returns up to
three plain-English tips. They are only shown when an attempt is NOT a match, and the ranges
are wide (10th-90th percentile of real signers) so natural variation is not flagged.

Usage (from C:\\asl_citizen_download):  .\\venv\\Scripts\\python.exe expansion_more\\sign_profiles_109.py
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "expansion_100"))
from robust_features import to_robust_features  # noqa: E402

OUT = ROOT / "models_robust_109" / "sign_profiles.json"
KEYS = ("height", "open_dom", "open_other", "both", "v_range", "lift", "gap")


def measure(raw32):
    """raw32: (T, 225) landmark sequence -> dict of measurements (missing keys if not visible)."""
    F = to_robust_features(np.asarray(raw32, np.float32)[None])[0]
    dom, oth, inter = F[:, :58], F[:, 58:116], F[:, 116:119]
    dp, op = dom[:, 0] > 0, oth[:, 0] > 0
    m = {"both": float((dp & op).mean())}
    if dp.sum() >= 3:
        wy = dom[dp, 2]
        k = max(1, int(dp.sum()) // 4)
        m["height"] = float(np.median(wy))
        m["open_dom"] = float(dom[dp, 48:52].mean())
        m["v_range"] = float(np.ptp(wy))
        m["lift"] = float(np.min(wy) - wy[:k].mean())
    if (dp & op).sum() >= 2:
        m["open_other"] = float(oth[dp & op, 48:52].mean())
        m["gap"] = float(np.median(inter[dp & op, 2]))
    return m


def build():
    d = np.load(HERE / "dataset_landmarks_109.npz")
    classes = list(d["classes"])
    tr = d["split"] == "train"
    X, y = d["X"][tr], d["y"][tr]
    profiles = {}
    for i, sign in enumerate(classes):
        ms = [measure(x) for x in X[y == i]]
        prof = {}
        for k in KEYS:
            vals = [m[k] for m in ms if k in m]
            if len(vals) >= 5:
                prof[k] = [float(np.percentile(vals, p)) for p in (10, 50, 90)]
        profiles[sign] = prof
    OUT.write_text(json.dumps(profiles, indent=1), encoding="utf-8")
    print(f"wrote {OUT} for {len(profiles)} signs")
    return profiles


def coaching_tips(raw32, sign, profiles, max_tips=3):
    """Plain-English tips for one attempt at `sign`, most important first."""
    prof = profiles.get(sign) or {}
    m = measure(raw32)
    tips = []  # (severity, text)

    def rng(k):
        return prof.get(k)

    two_handed = rng("both") is not None and rng("both")[1] >= 0.2
    if two_handed and m.get("both", 0) < 0.05:
        tips.append((3.0, f"{sign} uses both hands. Keep both hands in the camera view."))

    h = rng("height")
    if h and "height" in m:
        lo, mid, hi = h
        if m["height"] < lo - 0.18:
            where = "in front of your chest" if mid > 0.25 else "near your chin" if mid > -0.1 else "near your face"
            tips.append((2.5 + (lo - m["height"]), f"Sign lower, {where}, like the example."))
        elif m["height"] > hi + 0.18:
            where = "near your face" if mid < -0.1 else "near your chin" if mid < 0.25 else "in front of your chest"
            tips.append((2.5 + (m["height"] - hi), f"Sign higher, {where}, like the example."))

    o = rng("open_dom")
    if o and "open_dom" in m:
        lo, mid, hi = o
        if mid < 1.25 and m["open_dom"] > hi + 0.2:
            tips.append((2.0, "Close your signing hand more, like the example (a fist or bent fingers)."))
        elif mid > 1.6 and m["open_dom"] < lo - 0.2:
            tips.append((2.0, "Open your signing hand more and straighten your fingers, like the example."))

    oo = rng("open_other")
    if two_handed and oo and "open_other" in m:
        lo, mid, hi = oo
        if mid > 1.6 and m["open_other"] < lo - 0.2:
            tips.append((2.2, "Keep your other hand flat and open, like the example."))
        elif mid < 1.25 and m["open_other"] > hi + 0.2:
            tips.append((1.8, "Close your other hand more, like the example."))

    # Dataset signers start with their hands resting down and raise them into the sign, so
    # almost every sign shows a large up/down range. A tiny range usually means the hands
    # were already up when recording started, or the movement was very small.
    v = rng("v_range")
    if v and "v_range" in m:
        lo, mid, hi = v
        if m["v_range"] < lo * 0.6:
            tips.append((1.9, "Start with your hands resting down, then raise them and sign with the full movement, like the example."))
        elif m["v_range"] > hi * 1.6:
            tips.append((1.2, "Make the movement smaller and calmer, like the example."))

    tips.sort(key=lambda t: -t[0])
    return [t for _, t in tips[:max_tips]]


if __name__ == "__main__":
    build()
