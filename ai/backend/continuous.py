"""
continuous.py - Continuous (multi-sign) recognition for SignBridge AI.

ASL Citizen contains ISOLATED signs only (one sign per video, starting and ending with
the hands at rest). There is no sentence data to train on, so continuous recognition
here works by:

  1. Segmenting a longer recording into individual signs, using the pauses between them:
     a sign is a run of frames where a hand is visible and raised; a boundary is a run of
     frames where the hands are lowered / out of view (the learner pauses briefly).
  2. Rebuilding each segment like a dataset clip (the sign plus some rest frames on each
     side, resampled to 32 frames) and classifying it with the SAME isolated-sign model.
  3. Returning the signs IN THE ORDER THEY WERE PERFORMED, with confidence. A segment the
     model is not confident about is returned as "unclear"; signs outside the model's
     vocabulary can never be produced.

Fluent signing without pauses (co-articulation) is out of scope: the model never saw it.

Feature layout (landmark_utils.frame_features, normalised to shoulder centre / width):
    0..98    pose (33 x 3)      99..161  left hand (21 x 3)     162..224 right hand (21 x 3)
    y grows DOWNWARD; 0 = shoulder line, ~1 shoulder-width below = lower chest.
"""
from dataclasses import dataclass, field
from typing import Callable, List, Optional

import numpy as np

from landmark_utils import resample_sequence

LEFT_WRIST = 99      # x index of left-hand landmark 0 (wrist)
RIGHT_WRIST = 162    # x index of right-hand landmark 0 (wrist)


@dataclass
class SegmenterConfig:
    fps: float = 15.0            # frames per second of the feature sequence
    rest_y: float = 1.6          # a visible hand below this (shoulder widths under the shoulder line) counts as resting
    # min_gap_s / context_s tuned on the 25-sign VALIDATION split (300 joined sentences):
    # count of signs found was exact in 100% of sentences; rest_y made no difference 1.2-2.0.
    # Diagnosis on single clips: 3-frame hand-tracking drop-outs split one sign in two
    # (-> gap 0.27 s = 4 frames) and signers whose hands MediaPipe found in only 3-4 frames
    # were dropped entirely (-> min sign 0.2 s).
    min_gap_s: float = 0.27      # a pause at least this long separates two signs
    min_sign_s: float = 0.2      # shorter active runs are ignored (noise / hand passing through)
    max_sign_s: float = 4.0      # longer runs are split at their stillest point
    context_s: float = 0.3       # rest frames added before/after each sign (like a dataset clip)


@dataclass
class Segment:
    start: int
    end: int                       # exclusive
    active_start: int
    active_end: int
    probs: Optional[np.ndarray] = None
    meta: dict = field(default_factory=dict)


def active_frames(features: np.ndarray, cfg: SegmenterConfig) -> np.ndarray:
    """Boolean per frame: at least one hand is visible AND raised above the rest line."""
    T = len(features)
    act = np.zeros(T, dtype=bool)
    for wrist in (LEFT_WRIST, RIGHT_WRIST):
        hand = features[:, wrist - 0: wrist + 63]
        present = np.any(hand != 0, axis=1)
        y = features[:, wrist + 1]
        act |= present & (y < cfg.rest_y)
    return act


def _runs(mask: np.ndarray):
    """[(start, end_exclusive)] of consecutive True values."""
    out, start = [], None
    for i, v in enumerate(mask):
        if v and start is None:
            start = i
        elif not v and start is not None:
            out.append((start, i)); start = None
    if start is not None:
        out.append((start, len(mask)))
    return out


def _wrist_speed(features: np.ndarray) -> np.ndarray:
    speed = np.zeros(len(features))
    for wrist in (LEFT_WRIST, RIGHT_WRIST):
        xy = features[:, wrist: wrist + 2]
        present = np.any(features[:, wrist: wrist + 63] != 0, axis=1)
        d = np.zeros(len(features))
        d[1:] = np.linalg.norm(np.diff(xy, axis=0), axis=1)
        d[1:] *= present[1:] & present[:-1]
        speed = np.maximum(speed, d)
    return speed


def segment(features: np.ndarray, cfg: SegmenterConfig = SegmenterConfig()) -> List[Segment]:
    """Split a (T, 225) feature sequence into sign segments, in temporal order."""
    T = len(features)
    if T == 0:
        return []
    act = active_frames(features, cfg)
    gap = max(1, int(round(cfg.min_gap_s * cfg.fps)))
    # Close short gaps (brief tracking drop-outs inside one sign)
    runs = _runs(act)
    merged = []
    for s, e in runs:
        if merged and s - merged[-1][1] < gap:
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))
    min_len = max(1, int(round(cfg.min_sign_s * cfg.fps)))
    merged = [(s, e) for s, e in merged if e - s >= min_len]

    # Split overly long runs (a learner who never lowered their hands) at the stillest frame
    max_len = int(round(cfg.max_sign_s * cfg.fps))
    speed = _wrist_speed(features)
    split_runs = []
    stack = list(merged)
    while stack:
        s, e = stack.pop(0)
        if e - s <= max_len:
            split_runs.append((s, e)); continue
        lo, hi = s + min_len, e - min_len
        cut = lo + int(np.argmin(speed[lo:hi])) if hi > lo else (s + e) // 2
        stack[:0] = [(s, cut), (cut, e)]
    split_runs.sort()

    # Add rest context on each side, never past the midpoint to the neighbouring sign
    ctx = int(round(cfg.context_s * cfg.fps))
    segs = []
    for i, (s, e) in enumerate(split_runs):
        left_lim = 0 if i == 0 else (split_runs[i - 1][1] + s) // 2
        right_lim = T if i == len(split_runs) - 1 else (e + split_runs[i + 1][0]) // 2
        segs.append(Segment(max(left_lim, s - ctx), min(right_lim, e + ctx), s, e))
    return segs


def hand_motion(features: np.ndarray) -> np.ndarray:
    """Per-frame movement of each hand's centre (hand landmarks when tracked, else the pose
    wrist), in shoulder widths; the larger of the two hands."""
    T = len(features)
    out = np.zeros(T)
    if T < 2:
        return out
    for hand, pose_wrist in ((slice(99, 162), 15), (slice(162, 225), 16)):
        h = features[:, hand].reshape(T, 21, 3)
        present = np.abs(h).sum(axis=(1, 2)) > 0
        c = np.where(present[:, None], h[:, :, :2].mean(axis=1),
                     features[:, pose_wrist * 3: pose_wrist * 3 + 2])
        d = np.zeros(T)
        d[1:] = np.linalg.norm(np.diff(c, axis=0), axis=1)
        out = np.maximum(out, d)
    return out


# Learners often sign slowly or hold the final hand shape while waiting for the answer
# (measured on live attempts: signs lasting 2-3.4 s with the hands nearly still, against
# 0.9 s in the dataset). Squeezing still stretches down to keep_s makes the timing look like
# a dataset clip again: on test signers with a 2 s hold added, 61% -> 73% right (74% unheld).
HOLD_STILL = 0.05    # per-frame movement below this counts as holding still (dataset median 0.12)
HOLD_KEEP_S = 0.3


def squeeze_holds(features: np.ndarray, fps: float = 15.0,
                  keep_s: float = HOLD_KEEP_S, still: float = HOLD_STILL) -> np.ndarray:
    """Drop frames from long still stretches, keeping at most keep_s of each."""
    mv = hand_motion(features)
    keep_n = max(1, int(round(keep_s * fps)))
    keep, run = [], 0
    for i in range(len(features)):
        run = run + 1 if mv[i] < still else 0
        if run <= keep_n:
            keep.append(i)
    return features[keep] if len(keep) >= 4 else features


QUESTION_SIGNS = {"WHAT", "WHERE", "WHO", "WHY", "HOW", "WHEN"}
TIME_SIGNS = {"NOW", "TODAY", "TOMORROW", "YESTERDAY", "MORNING", "NIGHT", "LATER", "WEEK", "TIME"}
# Signs after which a new clause starts ("Sorry, I ...", "Hello, I ...")
OPENER_SIGNS = {"HELLO", "SORRY", "THANK YOU", "PLEASE", "YES", "NO"}
# Signs that stand for several English words: (as subject, elsewhere)
ONE_SIGN_MANY_WORDS = {
    "DO": ("do/does", "do/does"),
    "HE": ("he/she/it", "him/her/it"),
    "HIS": ("his/her/its", "his/her/its"),
    "THEY": ("they", "them"),
}


def render_english(signs: List[Optional[str]]) -> str:
    """Write the recognised signs as English text using fixed rules only.
    Never adds a word that was not signed (ASL grammar differs from English, so the
    result can read like 'My mother sick.'); unclear segments are shown as [unclear]."""
    words = []
    subject_slot = True                     # sentence start, or right after a time sign
    for s in signs:
        if s is None:
            words.append("[unclear]"); subject_slot = False; continue
        if s == "ME":
            words.append("I" if subject_slot else "me")
        elif s in ONE_SIGN_MANY_WORDS:
            # one ASL sign, several English words: show them all ("he/she/it")
            words.append(ONE_SIGN_MANY_WORDS[s][0 if subject_slot else 1])
        else:
            words.append(s.lower())
        subject_slot = s in TIME_SIGNS or s in OPENER_SIGNS
    if not words:
        return ""
    text = " ".join(words)
    text = text[0].upper() + text[1:]
    return text + ("?" if any(s in QUESTION_SIGNS for s in signs if s) else ".")


def align_to_target(target: List[str], segments: list, close_min_prob: float = 0.10) -> dict:
    """Align the signs performed (segments from recognise_sequence) with a target sentence.
    Each target sign gets: match | close | wrong | missing; extra performed signs are listed.
    'close' = the target sign was among the segment's top 3 guesses with >= close_min_prob.
    A missing sign that was performed elsewhere in the sentence is flagged out_of_order."""
    perf = [s.get("sign") for s in segments]

    def sub_cost(t, seg):
        if seg.get("sign") == t:
            return 0.0
        if any(name == t and p >= close_min_prob for name, p in seg.get("top_predictions", [])):
            return 0.5
        return 1.0

    n, m = len(target), len(segments)
    D = [[0.0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1): D[i][0] = i
    for j in range(1, m + 1): D[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i][j] = min(D[i - 1][j] + 1, D[i][j - 1] + 1, D[i - 1][j - 1] + sub_cost(target[i - 1], segments[j - 1]))

    items, extras = [], []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and D[i][j] == D[i - 1][j - 1] + sub_cost(target[i - 1], segments[j - 1]):
            seg, t = segments[j - 1], target[i - 1]
            c = sub_cost(t, seg)
            verdict = "match" if c == 0 else "close" if c == 0.5 else "wrong"
            items.append({"target": t, "verdict": verdict, "performed": seg.get("sign"),
                          "confidence": seg.get("confidence"), "top_predictions": seg.get("top_predictions"),
                          "start_s": seg.get("start_s"), "end_s": seg.get("end_s")})
            i, j = i - 1, j - 1
        elif i > 0 and D[i][j] == D[i - 1][j] + 1:
            items.append({"target": target[i - 1], "verdict": "missing", "performed": None})
            i -= 1
        else:
            seg = segments[j - 1]
            extras.append({"performed": seg.get("sign"), "confidence": seg.get("confidence"),
                           "start_s": seg.get("start_s"), "end_s": seg.get("end_s")})
            j -= 1
    items.reverse(); extras.reverse()

    performed_elsewhere = {e["performed"] for e in extras} | {it["performed"] for it in items if it["verdict"] == "wrong"}
    for it in items:
        if it["verdict"] in ("missing", "wrong") and it["target"] in performed_elsewhere:
            it["out_of_order"] = True

    matched = sum(it["verdict"] == "match" for it in items)
    return {
        "items": items,
        "extra": extras,
        "matched": matched,
        "close": sum(it["verdict"] == "close" for it in items),
        "total": len(target),
        "all_correct": matched == len(target) and not extras,
        # "close" counts as recognized (a pass), like single-sign Teacher Mode
        "recognized": matched + sum(it["verdict"] == "close" for it in items),
        "all_recognized": matched + sum(it["verdict"] == "close" for it in items) == len(target) and not extras,
        "performed_order": perf,
    }


def recognise_sequence(
    features: np.ndarray,
    classify: Callable[[np.ndarray], np.ndarray],
    classes: List[str],
    cfg: SegmenterConfig = SegmenterConfig(),
    min_confidence: float = 0.38,
):
    """Segment + classify. `classify` maps a (32, 225) array to class probabilities.
    Returns a list of dicts in performance order."""
    out = []
    for seg in segment(features, cfg):
        probs = classify(resample_sequence(features[seg.start: seg.end], 32))
        order = np.argsort(probs)[::-1]
        top, p = classes[int(order[0])], float(probs[order[0]])
        out.append({
            "sign": top if p >= min_confidence else None,
            "confidence": p,
            "top_predictions": [[classes[int(i)], float(probs[i])] for i in order[:3]],
            "start_s": round(seg.active_start / cfg.fps, 2),
            "end_s": round(seg.active_end / cfg.fps, 2),
            "status": "recognized" if p >= min_confidence else "unclear",
            "probs": probs,
        })
    return out
