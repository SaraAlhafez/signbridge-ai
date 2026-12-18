"""
robust_features.py - Movement-focused, variation-tolerant inputs for the robust SignBridge model.

Input : raw landmark sequences, exactly what the backend and training already produce
        (N, T, 225) = 33 pose + 21 left hand + 21 right hand points, x/y/z, normalised to the
        shoulder centre and shoulder width by landmark_utils.frame_features.
Output: (N, T, F) features that describe the SIGN rather than the exact pose:

  * Dominant hand first: each clip is mirrored if the left hand does the signing, so left-
    and right-handed signers look the same to the model.
  * Short tracking gaps (<= 3 frames) in a hand are filled by interpolation.
  * Per hand: present flag; wrist position relative to the shoulders AND to the nose (where
    the sign happens); hand SHAPE as finger points relative to the wrist, scaled by hand size
    and turned upright (tolerant to distance and hand angle); the hand's angle as cos/sin
    (kept, but training varies it); finger extension and thumb-to-finger distances;
    wrist velocity (the movement).
  * Between hands: relative position and distance (e.g. fist on palm for HELP).
  * Upper-body pose (nose, elbows, wrists) from the body tracker: still there when the hand
    tracker misses a hand.

augment_raw() applies natural variation to raw sequences during training only.
"""
import numpy as np
import torch
import torch.nn as nn

POSE = slice(0, 99)
LH = slice(99, 162)
RH = slice(162, 225)
NOSE, L_SH, R_SH, L_EL, R_EL, L_WR, R_WR = 0, 11, 12, 13, 14, 15, 16
POSE_MIRROR = list(range(33))
for a, b in [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16), (17, 18),
             (19, 20), (21, 22), (23, 24), (25, 26), (27, 28), (29, 30), (31, 32)]:
    POSE_MIRROR[a], POSE_MIRROR[b] = b, a
TIPS = [4, 8, 12, 16, 20]
FEATURES_PER_HAND = 1 + 2 + 2 + 40 + 2 + 5 + 4 + 2   # 58
NUM_FEATURES = 2 * FEATURES_PER_HAND + 3 + 10       # 129


def _split(X):
    N, T, _ = X.shape
    return (X[..., POSE].reshape(N, T, 33, 3).copy(),
            X[..., LH].reshape(N, T, 21, 3).copy(),
            X[..., RH].reshape(N, T, 21, 3).copy())


def _fill_gaps(hand, max_gap=3):
    """hand: (T, 21, 3). Linearly fill runs of missing frames of length <= max_gap."""
    present = np.abs(hand).sum((1, 2)) > 0
    idx = np.where(present)[0]
    if len(idx) < 2:
        return hand
    for a, b in zip(idx[:-1], idx[1:]):
        gap = b - a - 1
        if 0 < gap <= max_gap:
            for k in range(1, gap + 1):
                t = k / (gap + 1)
                hand[a + k] = (1 - t) * hand[a] + t * hand[b]
    return hand


def _hand_features(hand, present, nose_xy):
    """hand: (N, T, 21, 3); present: (N, T). Returns (N, T, 58)."""
    xy = hand[..., :2]
    wrist = xy[:, :, 0]                                   # (N, T, 2)
    rel = xy - wrist[:, :, None]                          # (N, T, 21, 2)
    size = np.linalg.norm(rel[:, :, 9], axis=-1)          # wrist -> middle-finger knuckle
    size = np.where(size > 1e-4, size, 1.0)
    rel = rel / size[..., None, None]
    ang = np.arctan2(rel[:, :, 9, 0], -rel[:, :, 9, 1])   # 0 when the hand points up
    c, s = np.cos(-ang), np.sin(-ang)
    rx = c[..., None] * rel[..., 0] - s[..., None] * rel[..., 1]
    ry = s[..., None] * rel[..., 0] + c[..., None] * rel[..., 1]
    shape = np.stack([rx, ry], -1)[:, :, 1:].reshape(*rx.shape[:2], 40)
    ext = np.linalg.norm(rel[:, :, TIPS], axis=-1)                       # (N, T, 5)
    thumb = np.linalg.norm(rel[:, :, [8, 12, 16, 20]] - rel[:, :, 4:5], axis=-1)  # (N, T, 4)
    vel = np.zeros_like(wrist)
    vel[:, 1:] = wrist[:, 1:] - wrist[:, :-1]
    both = present[:, 1:] & present[:, :-1]
    vel[:, 1:] *= both[..., None]
    feats = np.concatenate([
        present[..., None].astype(np.float32),
        wrist, wrist - nose_xy,
        shape,
        np.stack([np.cos(ang), np.sin(ang)], -1),
        ext, thumb,
        vel * 5.0,
    ], -1)
    return feats * present[..., None]


def to_robust_features(X):
    """X: (N, T, 225) raw landmark sequences -> (N, T, 129) float32."""
    X = np.asarray(X, np.float32)
    if X.ndim == 2:
        X = X[None]
    pose, lh, rh = _split(X)
    N, T = X.shape[:2]
    out = np.zeros((N, T, NUM_FEATURES), np.float32)
    for i in range(N):
        p, l, r = pose[i], _fill_gaps(lh[i]), _fill_gaps(rh[i])
        lp = np.abs(l).sum((1, 2)) > 0
        rp = np.abs(r).sum((1, 2)) > 0

        def score(h, pr):
            w = h[pr, 0, :2]
            return pr.sum() + (np.linalg.norm(np.diff(w, axis=0), axis=1).sum() * 10 if len(w) > 1 else 0)
        if score(l, lp) > score(r, rp):          # left hand signs: mirror so it becomes "right"
            p = p[:, POSE_MIRROR].copy(); p[..., 0] *= -1
            l, r = r.copy(), l.copy(); l[..., 0] *= -1; r[..., 0] *= -1
            l[~(np.abs(l).sum((1, 2)) > 0)] = 0; r[~(np.abs(r).sum((1, 2)) > 0)] = 0
            lp, rp = rp, lp
        dom, dom_p, oth, oth_p = r, rp, l, lp
        nose = p[:, NOSE, :2]
        fd = _hand_features(dom[None], dom_p[None], nose[None])[0]
        fo = _hand_features(oth[None], oth_p[None], nose[None])[0]
        both = (dom_p & oth_p)[:, None]
        inter = np.concatenate([oth[:, 0, :2] - dom[:, 0, :2],
                                np.linalg.norm(oth[:, 0, :2] - dom[:, 0, :2], axis=-1, keepdims=True)], -1) * both
        pose_present = (np.abs(p).sum((1, 2)) > 0)[:, None]
        body = p[:, [NOSE, L_EL, R_EL, L_WR, R_WR], :2].reshape(T, 10) * pose_present
        out[i] = np.concatenate([fd, fo, inter, body], -1)
    # cap rare spikes (e.g. a hand detected as a few pixels wide)
    return np.clip(np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0), -8.0, 8.0)


# ---------------------------------------------------------------------------
# Training-time variation (raw 225 sequences). Never used at inference.
# ---------------------------------------------------------------------------
def _rot_xy(pts, deg, center=None):
    a = np.deg2rad(deg); c, s = np.cos(a), np.sin(a)
    q = pts[..., :2] - (0 if center is None else center)
    x = c * q[..., 0] - s * q[..., 1]; y = s * q[..., 0] + c * q[..., 1]
    out = pts.copy()
    out[..., 0] = x + (0 if center is None else center[..., 0])
    out[..., 1] = y + (0 if center is None else center[..., 1])
    return out


def augment_raw(seq, rng):
    """seq: (T, 225) raw. Returns a varied copy of the same length."""
    T = len(seq)
    s = seq.copy()
    pose, lh, rh = s[:, POSE].reshape(T, 33, 3), s[:, LH].reshape(T, 21, 3), s[:, RH].reshape(T, 21, 3)
    pres = [np.abs(b).sum((1, 2)) > 0 for b in (pose, lh, rh)]

    # whole-body tilt and distance from the camera
    deg = rng.uniform(-15, 15); sc = rng.uniform(0.8, 1.25)
    for b, pr in zip((pose, lh, rh), pres):
        b[:] = np.where(pr[:, None, None], _rot_xy(b, deg) * sc, 0)

    # hand angle around the wrist, and looser / tighter fingers
    for b, pr in zip((lh, rh), pres[1:]):
        d = rng.uniform(-25, 25)
        b[:] = np.where(pr[:, None, None], _rot_xy(b, d, center=b[:, :1, :2]), 0)
        jitter = rng.normal(0, 0.02, b.shape); jitter[:, 0] = 0
        b[:] = np.where(pr[:, None, None], b + jitter, 0)

    s[:, POSE], s[:, LH], s[:, RH] = pose.reshape(T, 99), lh.reshape(T, 63), rh.reshape(T, 63)

    # the less-visible hand missed by the detector in some frames
    if rng.random() < 0.35:
        ln, rn = pres[1].sum(), pres[2].sum()
        blk = LH if ln < rn else RH
        drop = rng.random(T) < rng.uniform(0.2, 0.8)
        s[drop, blk] = 0
    # random single-frame hand drop-outs
    for blk in (LH, RH):
        drop = rng.random(T) < 0.08
        s[drop, blk] = 0

    # speed and frame-rate variation: keep a random subset of frames, stretch in time
    keep = rng.uniform(0.45, 1.0)
    idx = np.sort(rng.choice(T, size=max(6, int(T * keep)), replace=False))
    warp = rng.uniform(0.8, 1.25)
    sub = s[idx]
    m = len(sub)
    pos = np.clip(np.linspace(0, m - 1, T) * warp - (warp - 1) * (m - 1) / 2, 0, m - 1)
    s = sub[np.round(pos).astype(int)]

    noise = rng.normal(0, 0.005, s.shape).astype(np.float32)
    s = np.where(s != 0, s + noise, 0)
    if rng.random() < 0.5:                        # left/right mirror (features canonicalise it)
        pose, lh, rh = s[:, POSE].reshape(T, 33, 3), s[:, LH].reshape(T, 21, 3), s[:, RH].reshape(T, 21, 3)
        pose = pose[:, POSE_MIRROR]; pose[..., 0] *= -1
        lh2, rh2 = rh.copy(), lh.copy(); lh2[..., 0] *= -1; rh2[..., 0] *= -1
        s = np.concatenate([pose.reshape(T, 99), lh2.reshape(T, 63), rh2.reshape(T, 63)], 1)
        s[:, POSE] = np.where(np.abs(s[:, POSE]) > 0, s[:, POSE], 0)
    return s.astype(np.float32)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
class RobustSignNet(nn.Module):
    """Input projection -> 2-layer bidirectional GRU -> attention + mean pooling -> classes."""

    def __init__(self, num_classes, in_dim=NUM_FEATURES, hidden=160, layers=2, dropout=0.3):
        super().__init__()
        self.norm = nn.LayerNorm(in_dim)
        self.proj = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.Dropout(dropout))
        self.gru = nn.GRU(hidden, hidden, num_layers=layers, batch_first=True,
                          bidirectional=True, dropout=dropout)
        self.att = nn.Linear(2 * hidden, 1)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(4 * hidden, num_classes))

    def forward(self, x):
        h, _ = self.gru(self.proj(self.norm(x)))
        w = torch.softmax(self.att(h), dim=1)
        pooled = torch.cat([(w * h).sum(1), h.mean(1)], -1)
        return self.head(pooled)


class RawInputWrapper(nn.Module):
    """Lets the backend call the robust model with raw (B, 32, 225) landmarks, like the GRU."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        f = torch.from_numpy(to_robust_features(x.detach().cpu().numpy())).to(x.device)
        return self.net(f)
