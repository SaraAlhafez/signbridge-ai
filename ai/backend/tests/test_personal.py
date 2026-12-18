import json
import sys
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "backend"), str(ROOT / "expansion_100")]
import personal  # noqa: E402

CLASSES = ["DO", "HELLO", "THANK YOU", "YOU"]


def clip(n=20, hand_frames=10):
    """Fake landmark clip: pose everywhere, a hand in the first `hand_frames` frames."""
    x = np.zeros((n, 225), np.float32)
    x[:, :99] = 0.1
    x[:hand_frames, 99:162] = 0.2
    return x


def write_attempt(d: Path, stamp: str, target: str, top_sign: str, top_p=0.9, hand_frames=10):
    name = f"{stamp}-sign-{target.replace(' ', '_') if target else 'none'}.npz"
    np.savez_compressed(d / name, features=clip(hand_frames=hand_frames), mode="sign", target=target,
                        fps=15.0, top=json.dumps([[top_sign, top_p]]), stage="x")


# ---------------- Task 1: storage ----------------
def test_save_and_list_round_trip_with_space_in_name(tmp_path):
    a = personal.save_sample(tmp_path, "THANK YOU", clip(), 15.0)
    time.sleep(0.01)
    b = personal.save_sample(tmp_path, "THANK YOU", clip(), 15.0)
    c = personal.save_sample(tmp_path, "HELLO", clip(), 15.0)
    s = personal.list_samples(tmp_path)
    assert s["THANK YOU"] == [a, b]
    assert s["HELLO"] == [c]


def test_save_rejects_clip_without_hands(tmp_path):
    with pytest.raises(ValueError, match="no_hands"):
        personal.save_sample(tmp_path, "HELLO", clip(hand_frames=2), 15.0)
    assert personal.list_samples(tmp_path) == {}


def test_delete_refuses_unsafe_and_unknown_ids(tmp_path):
    outside = tmp_path / "x.npz"
    outside.write_bytes(b"keep")
    sd = tmp_path / "samples"
    i = personal.save_sample(sd, "HELLO", clip(), 15.0)
    assert personal.delete_sample(sd, "../x") is False
    assert personal.delete_sample(sd, "nope") is False
    assert outside.exists()
    assert personal.delete_sample(sd, i) is True
    assert personal.list_samples(sd) == {}


def test_collect_uses_teach_samples_and_labelled_attempts_only(tmp_path):
    sd, ad = tmp_path / "s", tmp_path / "a"
    ad.mkdir()
    personal.save_sample(sd, "HELLO", clip(), 15.0)
    write_attempt(ad, "20261201-100000", "YOU", "YOU")
    write_attempt(ad, "20261201-100001", "", "DO")                 # translator attempt: no label
    write_attempt(ad, "20261201-100002", "HELLO", "DO", hand_frames=1)  # no hands
    write_attempt(ad, "20261201-100003", "SLEEP", "DO")            # not a known class
    items = personal.collect(sd, ad, CLASSES)
    labels = sorted(CLASSES[i[1]] for i in items)
    assert labels == ["HELLO", "YOU"]
    assert all(i[0].shape == (32, 225) for i in items)


def test_split_holdout_takes_newest_30_percent_per_sign():
    seq = np.zeros((32, 225), np.float32)
    items = [(seq, 0, f"k{i:02d}") for i in range(10)] + [(seq, 1, f"k{i:02d}") for i in range(2)]
    train, hold = personal.split_holdout(items)
    assert sorted(k for _, l, k in hold if l == 0) == ["k07", "k08", "k09"]
    assert not [1 for _, l, _ in hold if l == 1]          # < 3 recordings: all go to training
    assert len(train) == 9


def test_weak_signs_worst_first(tmp_path):
    for i in range(4):
        write_attempt(tmp_path, f"20261201-10000{i}", "HELLO", "FATHER")
        write_attempt(tmp_path, f"20261201-11000{i}", "YOU", "YOU" if i else "DO")
    write_attempt(tmp_path, "20261201-120000", "DO", "CAR")      # only 1 try: ignored
    w = personal.weak_signs(tmp_path)
    assert [x["sign"] for x in w] == ["HELLO", "YOU"]
    assert w[0] == {"sign": "HELLO", "tries": 4, "correct": 0}
    assert w[1]["correct"] == 3


def test_attempt_summary_is_cached_until_a_new_attempt_appears(tmp_path, monkeypatch):
    for i in range(4):
        write_attempt(tmp_path, f"20261201-10000{i}", "HELLO", "FATHER")
    calls = []
    real = personal.np.load
    monkeypatch.setattr(personal.np, "load", lambda *a, **k: calls.append(1) or real(*a, **k))
    old, weak = personal.attempt_summary(tmp_path)
    assert old == 4 and weak[0]["sign"] == "HELLO"
    n = len(calls)
    personal.attempt_summary(tmp_path)
    assert len(calls) == n                       # nothing re-read
    write_attempt(tmp_path, "20261201-200000", "YOU", "YOU")
    old, _ = personal.attempt_summary(tmp_path)
    assert old == 5


# ---------------- Task 2: accept rule + trainer ----------------
@pytest.mark.parametrize("bu,au,bd,ad,ok", [
    (0.38, 0.77, 0.827, 0.808, True),    # improves, dataset drop 1.9 points
    (0.38, 0.77, 0.827, 0.806, False),   # dataset drop 2.1 points
    (0.50, 0.50, 0.827, 0.827, False),   # no improvement for her
])
def test_accept_rule(bu, au, bd, ad, ok):
    assert personal.accept(bu, au, bd, ad)[0] is ok


def test_trainer_refuses_without_data(tmp_path):
    (tmp_path / "live_attempts").mkdir()
    t = personal.Trainer()
    assert t.start(tmp_path, lambda p: None) is False
    assert t.status()["state"] == "idle"
    assert "record" in t.status()["message"].lower()


@pytest.fixture(scope="module")
def mini_root(tmp_path_factory):
    """Small copy of the project: 200 dataset clips, the real standard model, a few recordings."""
    import shutil
    r = tmp_path_factory.mktemp("root")
    (r / "expansion_more").mkdir()
    d = np.load(ROOT / "expansion_more" / "dataset_landmarks_109.npz")
    keep = np.concatenate([np.where(d["split"] == s)[0][:100] for s in ("train", "test")])
    np.savez(r / "expansion_more" / "dataset_landmarks_109.npz", X=d["X"][keep], y=d["y"][keep],
             split=d["split"][keep], classes=d["classes"])
    shutil.copytree(ROOT / "models_robust_109", r / "models_robust_109")
    (r / "live_attempts").mkdir()
    real = sorted((ROOT / "live_attempts").glob("*-sign-HELLO.npz"))[:6]
    for f in real:
        shutil.copy(f, r / "live_attempts" / f.name)
    assert len(real) >= 3
    return r


def test_trainer_real_mini_run_and_single_job(mini_root):
    t = personal.Trainer()
    done = []
    assert t.start(mini_root, done.append, rounds=1, subset=100) is True
    assert t.start(mini_root, done.append, rounds=1, subset=100) is False   # already running
    for _ in range(600):
        if t.status()["state"] != "running":
            break
        time.sleep(0.5)
    s = t.status()
    assert s["state"] in ("done", "rejected"), s
    for k in ("before_user", "after_user", "before_dataset", "after_dataset", "accepted", "message"):
        assert k in s["report"]
    assert len(done) == 1
    std = mini_root / "models_robust_109" / "best_model.pt"
    assert std.stat().st_size == (ROOT / "models_robust_109" / "best_model.pt").stat().st_size
    if s["state"] == "done":
        assert (mini_root / "models_personal" / "best_model.pt").is_file()
        assert done[0] == mini_root / "models_personal" / "best_model.pt"
    else:
        assert done[0] is None


# ---------------- Task 3: which weights to load ----------------
def test_weights_path(tmp_path):
    std, per = tmp_path / "std", tmp_path / "per"
    std.mkdir(); per.mkdir()
    assert personal.weights_path(std, per, {"use_personal": True}) == std / "best_model.pt"
    (per / "best_model.pt").write_bytes(b"x")
    assert personal.weights_path(std, per, {"use_personal": True}) == per / "best_model.pt"
    assert personal.weights_path(std, per, {"use_personal": False}) == std / "best_model.pt"
    assert personal.weights_path(std, per, {}) == std / "best_model.pt"


def test_settings_round_trip(tmp_path):
    f = tmp_path / "personal_settings.json"
    assert personal.load_settings(f) == {"use_personal": False}
    personal.save_settings(f, {"use_personal": True})
    assert personal.load_settings(f) == {"use_personal": True}
