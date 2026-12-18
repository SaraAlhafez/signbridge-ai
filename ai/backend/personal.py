"""
personal.py - "Teach the AI your signs".

The learner records her own signs (landmark numbers only, no video). A personal copy of the
standard 109-sign model is fine-tuned on those recordings plus her labelled Practice attempts,
checked on her newest recordings and on the dataset's unseen test signers, and only switched on
if it is better for her and not noticeably worse for other people.
Design: docs/superpowers/specs/2026-12-16-teach-the-ai-design.md
"""
import json
import re
import threading
import time
import traceback
from collections import defaultdict
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from landmark_utils import resample_sequence

MIN_HAND_FRAMES = 3          # fewer frames with a hand = the tracker never really saw the sign
HOLDOUT_FRACTION = 0.3       # newest 30% of each sign's recordings check the result
MAX_DATASET_DROP = 0.02      # dataset test accuracy may drop at most 2 points
ROUNDS = 4
REPEAT = 12                  # her clips are repeated (each with fresh variation) per round
LR = 3e-4
BATCH = 64

_ID_RE = re.compile(r"^\d{8}-\d{9}-[A-Z_]+$")


def _hand_frames(features: np.ndarray) -> int:
    x = np.asarray(features, np.float32)
    return int((np.abs(x[:, 99:225]).sum(1) > 0).sum()) if x.ndim == 2 and len(x) else 0


# ---------------------------------------------------------------- recordings
def save_sample(samples_dir: Path, sign: str, features: np.ndarray, fps: float) -> str:
    if _hand_frames(features) < MIN_HAND_FRAMES:
        raise ValueError("no_hands")
    samples_dir = Path(samples_dir)
    samples_dir.mkdir(parents=True, exist_ok=True)
    tag = sign.strip().upper().replace(" ", "_")
    while True:
        t = time.time()
        sid = time.strftime("%Y%m%d-%H%M%S", time.localtime(t)) + f"{int(t * 1000) % 1000:03d}-{tag}"
        if not (samples_dir / f"{sid}.npz").exists():
            break
        time.sleep(0.002)
    np.savez_compressed(samples_dir / f"{sid}.npz", features=np.asarray(features, np.float32),
                        sign=sign.strip().upper(), fps=float(fps))
    return sid


def _sign_of(sample_id: str) -> str:
    return sample_id.split("-", 2)[2].replace("_", " ")


def list_samples(samples_dir: Path) -> dict:
    out = defaultdict(list)
    d = Path(samples_dir)
    if d.is_dir():
        for f in sorted(d.glob("*.npz")):
            if _ID_RE.match(f.stem):
                out[_sign_of(f.stem)].append(f.stem)
    return dict(out)


def delete_sample(samples_dir: Path, sample_id: str) -> bool:
    if not _ID_RE.match(sample_id or ""):
        return False
    f = Path(samples_dir) / f"{sample_id}.npz"
    if not f.is_file():
        return False
    f.unlink()
    return True


def _labelled_attempts(attempts_dir: Path):
    """(stamp, target, features, top) for Practice attempts that name the sign she was asked for."""
    d = Path(attempts_dir)
    if not d.is_dir():
        return
    for f in sorted(d.glob("*-sign-*.npz")):
        if f.stem.endswith("-none"):
            continue
        try:
            z = np.load(f, allow_pickle=True)
            target = str(z["target"]).strip().upper()
            top = json.loads(str(z["top"])) if "top" in z.files else []
            yield f.stem[:15], target, z["features"], top
        except Exception:
            continue


def collect(samples_dir: Path, attempts_dir: Path, classes: list) -> list:
    """Every usable recording as (seq32, class index, sort key); sort key orders oldest -> newest."""
    idx = {c: i for i, c in enumerate(classes)}
    items = []
    for sign, ids in list_samples(samples_dir).items():
        if sign not in idx:
            continue
        for sid in ids:
            x = np.load(Path(samples_dir) / f"{sid}.npz")["features"]
            items.append((resample_sequence(x, 32), idx[sign], sid[:18]))
    for stamp, target, x, _ in _labelled_attempts(attempts_dir):
        if target in idx and _hand_frames(x) >= MIN_HAND_FRAMES:
            items.append((resample_sequence(x, 32), idx[target], stamp + "000"))
    return items


def split_holdout(items: list):
    by = defaultdict(list)
    for it in items:
        by[it[1]].append(it)
    train, hold = [], []
    for group in by.values():
        group.sort(key=lambda it: it[2])
        if len(group) < 3:
            train += group
            continue
        k = max(1, int(round(len(group) * HOLDOUT_FRACTION)))
        train += group[:-k]
        hold += group[-k:]
    return train, hold


def weak_signs(attempts_dir: Path, min_tries: int = 4) -> list:
    stats = defaultdict(lambda: [0, 0])
    for _, target, _, top in _labelled_attempts(attempts_dir):
        if not target or not top:
            continue
        stats[target][0] += 1
        stats[target][1] += int(str(top[0][0]).upper() == target)
    rows = [{"sign": s, "tries": n, "correct": c} for s, (n, c) in stats.items() if n >= min_tries]
    return sorted(rows, key=lambda r: (r["correct"] / r["tries"], -r["tries"]))


_summary_cache = {}


def attempt_summary(attempts_dir: Path):
    """(number of labelled Practice attempts, weak_signs) - re-read only when the folder changes
    (reading ~700 files took 4-6 s, and the Teach page asks every second while training)."""
    d = Path(attempts_dir)
    names = sorted(p.name for p in d.glob("*-sign-*.npz")) if d.is_dir() else []
    key = (str(d.resolve()), len(names), names[-1] if names else "")
    if _summary_cache.get("key") != key:
        old = sum(1 for _, t, _, _ in _labelled_attempts(d) if t)
        _summary_cache.update(key=key, value=(old, weak_signs(d)))
    return _summary_cache["value"]


# ---------------------------------------------------------------- settings / which weights
def load_settings(path: Path) -> dict:
    try:
        return {"use_personal": bool(json.loads(Path(path).read_text(encoding="utf-8")).get("use_personal"))}
    except Exception:
        return {"use_personal": False}


def save_settings(path: Path, settings: dict) -> None:
    Path(path).write_text(json.dumps({"use_personal": bool(settings.get("use_personal"))}), encoding="utf-8")


def weights_path(model_dir: Path, personal_dir: Path, settings: dict) -> Path:
    p = Path(personal_dir) / "best_model.pt"
    if settings.get("use_personal") and p.is_file():
        return p
    return Path(model_dir) / "best_model.pt"


# ---------------------------------------------------------------- training
def accept(before_user: float, after_user: float, before_ds: float, after_ds: float):
    if after_user <= before_user:
        return False, f"It did not get better at your signs ({before_user:.0%} -> {after_user:.0%})."
    if before_ds - after_ds > MAX_DATASET_DROP + 1e-9:
        return False, (f"It got worse for other people ({before_ds:.0%} -> {after_ds:.0%}), "
                       "so the standard model was kept.")
    return True, f"Your signs: {before_user:.0%} -> {after_user:.0%}."


class Trainer:
    """One training job at a time, in a background thread."""

    def __init__(self):
        self._lock = threading.Lock()
        self._s = {"state": "idle", "progress": 0.0, "message": "", "report": None}

    def status(self) -> dict:
        with self._lock:
            return dict(self._s)

    def _set(self, **kw):
        with self._lock:
            self._s.update(kw)

    def start(self, root: Path, on_done: Callable[[Optional[Path]], None],
              rounds: int = ROUNDS, subset: Optional[int] = None,
              model_dir_name: str = "models_robust_109") -> bool:
        root = Path(root)
        with self._lock:
            if self._s["state"] == "running":
                return False
        classes = json.loads((root / model_dir_name / "label_map.json").read_text(encoding="utf-8"))["classes"] \
            if (root / model_dir_name / "label_map.json").exists() else []
        items = collect(root / "personal_samples", root / "live_attempts", classes) if classes else []
        train, hold = split_holdout(items)
        if not items or not hold:
            self._set(state="idle", progress=0.0, report=None,
                      message="Please record at least 3 times for a sign first.")
            return False
        with self._lock:
            if self._s["state"] == "running":
                return False
            self._s = {"state": "running", "progress": 0.0, "message": "Starting...", "report": None}
        threading.Thread(target=self._run, daemon=True,
                         args=(root, model_dir_name, classes, items, train, hold, rounds, subset, on_done)).start()
        return True

    def _run(self, root, model_dir_name, classes, items, train, hold, rounds, subset, on_done):
        try:
            import torch
            import torch.nn as nn
            from robust_features import RobustSignNet, augment_raw, to_robust_features

            rng = np.random.default_rng(0)
            torch.manual_seed(0)
            d = np.load(root / "expansion_more" / "dataset_landmarks_109.npz")
            X, y, sp = d["X"].astype(np.float32), d["y"].astype(np.int64), d["split"]
            Xtr, ytr = X[sp == "train"], y[sp == "train"]
            Xte, yte = X[sp == "test"], y[sp == "test"]
            if subset:
                Xtr, ytr, Xte, yte = Xtr[:subset], ytr[:subset], Xte[:subset], yte[:subset]
            Fte = torch.from_numpy(to_robust_features(Xte))
            Fh = torch.from_numpy(to_robust_features(np.stack([i[0] for i in hold])))
            yh = np.array([i[1] for i in hold])
            ck = torch.load(root / model_dir_name / "best_model.pt", map_location="cpu")

            def fresh():
                m = RobustSignNet(num_classes=len(classes), **ck["hyperparams"])
                m.load_state_dict(ck["model_state"])
                return m

            def scores(m):
                m.eval()
                with torch.no_grad():
                    return (float((m(Fh).argmax(1).numpy() == yh).mean()),
                            float((m(Fte).argmax(1).numpy() == yte).mean()))

            def finetune(m, mine, p0, p1, label):
                U = np.repeat(np.stack([i[0] for i in mine]), REPEAT, 0)
                UY = np.repeat(np.array([i[1] for i in mine]), REPEAT)
                opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=1e-2)
                lossf = nn.CrossEntropyLoss(label_smoothing=0.1)
                for r in range(rounds):
                    aug = np.stack([augment_raw(x, rng) for x in Xtr])
                    ua = np.stack([augment_raw(x, rng) for x in U])
                    F = torch.from_numpy(to_robust_features(np.concatenate([Xtr, aug, ua])))
                    Y = torch.from_numpy(np.concatenate([ytr, ytr, UY]))
                    perm = torch.randperm(len(Y))
                    m.train()
                    nb = max(1, (len(perm) + BATCH - 1) // BATCH)
                    for bi, k in enumerate(range(0, len(perm), BATCH)):
                        b = perm[k:k + BATCH]
                        opt.zero_grad()
                        lossf(m(F[b]), Y[b]).backward()
                        nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                        opt.step()
                        if bi % 10 == 0:
                            self._set(progress=p0 + (p1 - p0) * (r + bi / nb) / rounds,
                                      message=f"{label} (round {r + 1} of {rounds})")
                return m

            self._set(message="Checking the standard model...")
            before_user, before_ds = scores(fresh())
            m = finetune(fresh(), train, 0.0, 0.5, "Learning your signs")
            after_user, after_ds = scores(m)
            ok, why = accept(before_user, after_user, before_ds, after_ds)
            report = {"before_user": before_user, "after_user": after_user,
                      "before_dataset": before_ds, "after_dataset": after_ds,
                      "recordings": len(items), "checked_on": len(hold),
                      "signs": sorted({classes[i[1]] for i in items}),
                      "accepted": ok, "message": why, "finished": time.strftime("%Y-%m-%d %H:%M")}
            if not ok:
                self._set(state="rejected", progress=1.0, message=why, report=report)
                on_done(None)
                return
            # Good: learn again from ALL her recordings (incl. the newest) and keep that model
            m = finetune(fresh(), items, 0.5, 1.0, "Final training on all your recordings")
            out = root / "models_personal"
            out.mkdir(exist_ok=True)
            torch.save({"arch": "robust_v1", "model_state": m.state_dict(), "hyperparams": ck["hyperparams"],
                        "classes": classes, "personal": True}, out / "best_model.pt")
            (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            self._set(state="done", progress=1.0, message=why, report=report)
            on_done(out / "best_model.pt")
        except Exception as exc:
            traceback.print_exc()
            self._set(state="error", message=f"Training failed: {exc}")
            try:
                on_done(None)
            except Exception:
                pass
