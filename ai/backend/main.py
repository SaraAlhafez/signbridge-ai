"""
FastAPI Backend for SignBridge AI
Exposes:
  - GET  /api/health
  - GET  /api/signs
  - POST /api/predict
  - POST /api/translate
"""

import sys
import io
import os
import json
import asyncio
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from collections import deque
from typing import Optional, List, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
from fastapi import FastAPI, File, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware
# Mediapipe will be imported lazily inside _worker_holistic

# Add parent dir to path so we can import landmark_utils and model definition
HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
sys.path.insert(0, str(PARENT))
sys.path.insert(0, str(HERE))   # <-- needed so asl_knowledge.py (in backend/) can be found

from landmark_utils import frame_features, resample_sequence, FEATURES_PER_FRAME
from asl_knowledge import ASL_SIGN_RULES, analyze_motion_sequence, evaluate_sign_and_generate_feedback

# Model architecture matching train_gru.py
class SignGRU(nn.Module):
    def __init__(self, input_size=225, hidden1=256, hidden2=128, num_classes=25, dropout=0.4):
        super().__init__()
        self.gru1 = nn.GRU(input_size, hidden1, batch_first=True)
        self.dropout1 = nn.Dropout(dropout)
        self.gru2 = nn.GRU(hidden1, hidden2, batch_first=True)
        self.dropout2 = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden2, num_classes)

    def forward(self, x):
        out, _ = self.gru1(x)
        out = self.dropout1(out)
        out, _ = self.gru2(out)
        out = self.dropout2(out)
        out = out[:, -1, :]
        return self.fc(out)

app = FastAPI(title="SignBridge AI API", version="1.0.0")

# Enable CORS for Vite frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global state
device = torch.device("cpu")
model: Optional[SignGRU] = None
classes: List[str] = []
holistic = None

# predict_video does heavy CPU work (OpenCV + MediaPipe + PyTorch). It runs on ONE dedicated
# worker thread so that (a) the server's event loop stays free to answer /api/health while
# a clip is being analysed, (b) clips are processed one at a time, and (c) MediaPipe always
# runs on the same thread that created its Holistic instance (see _worker_holistic).
inference_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="inference")
session_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="session")   # opens stream sessions
_worker_state = threading.local()


def _worker_holistic():
    # Lazy import Mediapipe to avoid pulling in heavy optional TF dependencies
    import os
    # Disable GPU and optional TensorFlow components for a lightweight import
    os.environ["MEDIAPIPE_DISABLE_GPU"] = "1"
    try:
        import mediapipe as mp
    except Exception as exc:
        raise RuntimeError(f"Failed to import Mediapipe: {exc}")
    h = getattr(_worker_state, "holistic", None)
    if h is None:
        h = mp.solutions.holistic.Holistic(
            static_image_mode=False,
            model_complexity=1,
            smooth_landmarks=True
        )
        _worker_state.holistic = h
    return h

TRAINING_ASPECT = 4 / 3   # ASL Citizen videos are almost all 640x480


def _match_training_aspect(frame):
    """Pad a frame with black bars to the 4:3 shape of the training videos.

    MediaPipe returns x and y as fractions of the image width and height separately, so the
    same pose gives different normalised features on a square or 16:9 frame than on 4:3.
    Measured on 150 test clips with the 100-sign model: 57.3% correct on 4:3 frames, 39.3%
    on square frames (what Teacher Mode used to request), 52.7% after padding to 4:3.
    Padding (not cropping) keeps the whole picture, so no hand is cut off."""
    h, w = frame.shape[:2]
    if h == 0 or w == 0 or abs(w / h - TRAINING_ASPECT) < 0.01:
        return frame
    if w / h < TRAINING_ASPECT:                  # too narrow (e.g. square): pad left and right
        new_w = int(round(h * TRAINING_ASPECT))
        left = (new_w - w) // 2
        return cv2.copyMakeBorder(frame, 0, 0, left, new_w - w - left, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    new_h = int(round(w / TRAINING_ASPECT))      # too wide (e.g. 16:9): pad top and bottom
    top = (new_h - h) // 2
    return cv2.copyMakeBorder(frame, top, new_h - h - top, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))


def _fresh_holistic():
    """New Holistic per clip, same settings as training extraction. Use as a context manager."""
    os.environ["MEDIAPIPE_DISABLE_GPU"] = "1"
    import mediapipe as mp
    return mp.solutions.holistic.Holistic(
        static_image_mode=False,
        model_complexity=1,
        smooth_landmarks=True
    )

# Frame buffer to build smooth sequences across consecutive requests
frame_buffer = deque(maxlen=32)

# Which trained model to serve:
#   "models_robust_109" = same training as models_robust, plus DO and 8 pronouns (DEFAULT)
#                     expansion_more/train_robust_109.py, test (unseen signers): 82.7%, top-3 94.3%
#   "models_robust" = variation-tolerant 100-sign model, expansion_100/train_robust.py
#                     test (unseen signers): 81.6%, top-3 93.9%
#   "models_100"    = first 100-sign GRU (expansion_100/train_gru_100.py), test 59.0%
#   "models"        = original 25-sign model (kept unchanged), test 67.6%
# Override with the environment variable SIGNBRIDGE_MODEL_DIR, e.g.  $env:SIGNBRIDGE_MODEL_DIR="models_100"
# If the requested model is missing, the next one in that list is used.
_requested_model = os.environ.get("SIGNBRIDGE_MODEL_DIR", "models_robust_109")
MODEL_DIR = PARENT / _requested_model
for _fallback in ("models_robust", "models_100", "models"):  # models_robust_109 falls back to models_robust
    if (MODEL_DIR / "best_model.pt").exists():
        break
    print(f"[AI] {MODEL_DIR} has no best_model.pt; trying {_fallback}.")
    MODEL_DIR = PARENT / _fallback
MODEL_PATH = MODEL_DIR / "best_model.pt"
LABEL_MAP_PATH = MODEL_DIR / "label_map.json"

# "Teach the AI your signs" (backend/personal.py). The standard model folder is never written;
# the learner's fine-tuned copy lives in models_personal/ and is used only when switched on.
import personal
PERSONAL_DIR = PARENT / "models_personal"
PERSONAL_SAMPLES_DIR = PARENT / "personal_samples"
PERSONAL_SETTINGS_PATH = PARENT / "personal_settings.json"
personal_trainer = personal.Trainer()
active_weights = None          # Path of the weights currently loaded


def load_ai_model():
    global model, classes, holistic, active_weights
    # Holistic model will be created lazily in _worker_holistic when needed
    # No Mediapipe import here to avoid TensorFlow protobuf conflicts
    pass

    if LABEL_MAP_PATH.exists():
        with open(LABEL_MAP_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
            if list(classes) != list(data["classes"]):   # never empty the list while signs are being read
                classes[:] = data["classes"]

    weights = personal.weights_path(MODEL_DIR, PERSONAL_DIR, personal.load_settings(PERSONAL_SETTINGS_PATH))
    if weights != MODEL_PATH:
        try:
            ck = torch.load(weights, map_location=device)
            if list(ck.get("classes", [])) != list(classes):
                raise ValueError("personal model was made for a different sign list")
        except Exception as exc:
            print(f"[AI] Personal model not usable ({exc}); using the standard model.", flush=True)
            weights = MODEL_PATH
    if weights.exists() and classes:
        ckpt = torch.load(weights, map_location=device)
        active_weights = weights
        hp = ckpt.get("hyperparams", {})
        if ckpt.get("arch") == "robust_v1":
            # Variation-tolerant model (expansion_100/train_robust.py). The wrapper takes the
            # same raw (B, 32, 225) landmarks as the GRU and computes its own features.
            sys.path.insert(0, str(PARENT / "expansion_100"))
            from robust_features import RobustSignNet, RawInputWrapper
            net = RobustSignNet(num_classes=len(classes), **hp).to(device)
            net.load_state_dict(ckpt["model_state"])
            m = RawInputWrapper(net).to(device)
        else:
            m = SignGRU(
                input_size=hp.get("input_size", 225),
                hidden1=hp.get("hidden1", 256),
                hidden2=hp.get("hidden2", 128),
                num_classes=len(classes),
                dropout=hp.get("dropout", 0.4)
            ).to(device)
            m.load_state_dict(ckpt["model_state"])
        m.eval()
        model = m
        print(f"[AI] Loaded {ckpt.get('arch', 'gru_v1')} model from {weights.parent.name} "
              f"(val_acc={ckpt.get('val_acc', 0):.1%}) with {len(classes)} classes")
    else:
        print("[AI] Model file not ready yet. Prediction will return fallback.")

def _warm_up_tracker():
    """Load MediaPipe's models once on the inference thread, so the learner's FIRST attempt
    is not ~2 s slower than the rest (measured: 1.9 s to start the first tracker, 0.03 s after)."""
    try:
        with _fresh_holistic() as h:
            h.process(np.zeros((480, 640, 3), dtype=np.uint8))
        print("[AI] Hand/body tracker warmed up", flush=True)
    except Exception as exc:
        print(f"[AI] Tracker warm-up skipped: {exc}", flush=True)


@app.on_event("startup")
def startup_event():
    load_ai_model()
    inference_executor.submit(_warm_up_tracker)

@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "model_dir": MODEL_DIR.name,
        "model_loaded": model is not None,
        "classes_count": len(classes),
        "classes": classes
    }

@app.get("/api/signs")
def get_signs():
    return {
        "signs": classes if classes else [
            "DOCTOR", "DRINK", "EAT", "FAMILY", "FINISH", "GO", "HELLO", "HELP",
            "HOW", "LIKE", "MOTHER", "NEED", "NO", "PLEASE", "SCHOOL", "SORRY",
            "THANK YOU", "WANT", "WATER", "WHAT", "WHERE", "WHO", "WHY", "WORK", "YES"
        ]
    }

@app.post("/api/reset_buffer")
def reset_buffer():
    global frame_buffer
    frame_buffer.clear()
    return {"status": "cleared"}

def _to_jsonable(obj):
    """Convert numpy scalars/arrays (and other non-JSON types) to plain Python.
    The feedback/observations dicts can contain np.float32 / np.bool_ values, which FastAPI
    cannot serialise: the response then fails AFTER the endpoint returns and the browser
    only sees a bare HTTP 500 (reported as a 'network error')."""
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    return str(obj)


@app.post("/api/predict_video")
async def predict_video(
    video: UploadFile = File(...),
    target_sign: Optional[str] = Form(None),
    vocab: Optional[str] = Form(None),
):
    # The analysis runs on the dedicated worker thread, so awaiting it does NOT block the
    # event loop. (Previously this ran inline and froze /api/health for several seconds,
    # which made the frontend show "AI Backend is offline" while the server was busy.)
    contents = await video.read()
    diag = {"vocab": vocab} if vocab else {}
    loop = asyncio.get_running_loop()
    try:
        result = await loop.run_in_executor(
            inference_executor, _run_predict_video, contents, target_sign, diag
        )
        result = _to_jsonable(result)
        diag = _to_jsonable(diag)
    except Exception as exc:
        # Return the real error as normal JSON. An unhandled exception becomes a bare HTTP 500
        # without CORS headers, which the browser reports as a "network error".
        traceback.print_exc()
        diag["stage"] = "server_error"
        diag["error"] = f"{type(exc).__name__}: {exc}"
        msg = f"The server hit an error while analysing the clip ({type(exc).__name__}: {exc})."
        result = {
            "status": "unrecognized",
            "predicted_sign": None,
            "confidence": 0.0,
            "is_correct": False,
            "feedback_speech": "I couldn't analyse your sign because the AI server hit an error.",
            "explanation": msg,
            "what_to_improve": "Check the backend terminal for the full error message.",
            "corrections": [],
            "no_hands_detected": False,
            "top_predictions": [],
            "feedback": {
                "status": "unrecognized",
                "is_correct": False,
                "feedback_speech": "The AI server hit an error while analysing the clip.",
                "explanation": msg,
                "what_to_improve": "Check the backend terminal."
            }
        }
    result["diagnostics"] = diag
    print("[predict_video] " + json.dumps(diag, default=str), flush=True)
    return result


def _run_predict_video(contents: bytes, target_sign: Optional[str], diag: dict):
    global model, holistic
    if model is None:
        load_ai_model()

    diag["target_sign"] = target_sign
    diag["model_loaded"] = model is not None

    if model is None or not classes:
        # Do NOT fall back to uniform probabilities: that made every clip look like
        # "unrecognized" and hid the real cause.
        diag["stage"] = "model_unavailable"
        msg = "The AI model is not loaded on the server."
        return {
            "status": "unrecognized",
            "predicted_sign": None,
            "confidence": 0.0,
            "is_correct": False,
            "feedback_speech": "I couldn't recognize your sign because the AI model is not loaded on the server.",
            "explanation": msg,
            "what_to_improve": "Check that models/best_model.pt and models/label_map.json exist, then restart the backend.",
            "corrections": [],
            "no_hands_detected": False,
            "top_predictions": [],
            "feedback": {
                "status": "unrecognized",
                "is_correct": False,
                "feedback_speech": "The AI model is not loaded on the server.",
                "explanation": msg,
                "what_to_improve": "Check the model files and restart the backend."
            }
        }

    temp_path = PARENT / f"temp_input_{os.getpid()}_{len(contents)}.webm"
    with open(temp_path, "wb") as f:
        f.write(contents)

    cap = cv2.VideoCapture(str(temp_path))
    raw_frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        raw_frames.append(frame)
    cap.release()
    diag["frames_decoded"] = len(raw_frames)

    try:
        if temp_path.exists():
            temp_path.unlink()
    except Exception:
        pass

    if len(raw_frames) == 0:
        diag["stage"] = "no_frames_decoded"
        return {
            "status": "unrecognized",
            "predicted_sign": None,
            "confidence": 0.0,
            "is_correct": False,
            "feedback_speech": "I couldn't recognize your sign. Please try again.",
            "explanation": "No video frames could be read from camera.",
            "what_to_improve": "Please ensure your camera is enabled.",
            "corrections": [],
            "no_hands_detected": True,
            "top_predictions": [],
            "feedback": {
                "status": "unrecognized",
                "is_correct": False,
                "feedback_speech": "I couldn't recognize your sign. Please try again.",
                "explanation": "No video frames captured.",
                "what_to_improve": "Check webcam connection."
            }
        }

    # Sample to at most 32 frames evenly to keep CPU inference under 1.5 seconds
    if len(raw_frames) > 32:
        indices = np.linspace(0, len(raw_frames) - 1, 32).astype(int)
        sampled_frames = [raw_frames[i] for i in indices]
    else:
        sampled_frames = raw_frames

    # A FRESH Holistic tracker for every clip, exactly like extract_landmarks.py did for
    # the training videos. Reusing one tracker (static_image_mode=False + smoothing) carried
    # hand positions over from the previous attempt into the first frames of the next one,
    # so the same signing could get a different prediction depending on what came before.
    features = []
    hand_flags = []
    out_of_view = []
    if sampled_frames:
        h0, w0 = sampled_frames[0].shape[:2]
        diag["frame_size"] = f"{w0}x{h0}"
    with _fresh_holistic() as clip_holistic:
        for frame in sampled_frames:
            rgb = cv2.cvtColor(_match_training_aspect(frame), cv2.COLOR_BGR2RGB)
            res = clip_holistic.process(rgb)
            vector, hands_found = frame_features(res)
            features.append(vector)
            hand_flags.append(hands_found)
            out_of_view.append(_wrists_out_of_view(res))

    diag["framing_problem"] = _framing_summary(hand_flags, out_of_view, diag)
    result = _predict_from_features(features, hand_flags, target_sign, diag)
    _save_attempt(features, "sign", target_sign, 0.0, result)
    return result


def _wrists_out_of_view(results):
    """True when MediaPipe's body tracker places BOTH wrists outside the picture (usually
    below the bottom edge) or marks them as not visible - the hands cannot be tracked then."""
    pl = getattr(results, "pose_landmarks", None)
    if pl is None:
        return False
    out = 0
    for idx in (15, 16):
        p = pl.landmark[idx]
        if p.y > 0.98 or p.y < 0.0 or p.x < 0.0 or p.x > 1.0 or getattr(p, "visibility", 1.0) < 0.5:
            out += 1
    return out == 2


FRAMING_HINT = ("I couldn't see your hands for most of the recording - they were below the bottom of "
                "the camera picture. Sit back or tilt the screen down so the camera shows you from your "
                "head to your waist, and sign at chest height.")


def _framing_summary(hand_flags, out_of_view_flags, diag):
    n = max(1, len(hand_flags))
    seen = sum(bool(h) for h in hand_flags) / n
    below = sum(bool(o) for o in out_of_view_flags) / n if out_of_view_flags else 0.0
    diag["hands_seen_ratio"] = round(seen, 2)
    diag["wrists_out_of_view_ratio"] = round(below, 2)
    # Dataset clips (3,108) show hands in >= 20% of frames 96.3% of the time (they include
    # rest frames with hands down); the learner's failed attempts showed 0-18%.
    return seen < 0.2 and below >= 0.3


_lookalikes_cache = None


def _lookalikes():
    """Sign pairs the model mixes up, with a hint saying how they differ
    (models_robust/lookalikes.json, made by expansion_100/lookalikes.py)."""
    global _lookalikes_cache
    if _lookalikes_cache is None:
        try:
            _lookalikes_cache = json.load(open(MODEL_DIR / "lookalikes.json", encoding="utf-8"))
        except Exception:
            _lookalikes_cache = {}
    return _lookalikes_cache.get("pairs", {})


def _lookalike_info(key):
    _lookalikes()
    return (_lookalikes_cache or {}).get(key, {})


def _lookalike_hint(sign, others, unsure=False):
    """How `sign` differs from a sign it is known to be confused with: first one the AI also
    considered (`others`), else its most-confused partner, so a sign like FATHER always shows
    how it differs from MOTHER. When the AI is unsure, how its top two guesses are made."""
    if not sign:
        return ""
    pairs = _lookalikes()
    by_sign = _lookalike_info("by_sign").get(sign, [])
    for other in list(others) + list(by_sign):
        if other and other != sign:
            entry = pairs.get("|".join(sorted((sign, other))))
            if entry:
                return entry["hint"]
    if unsure:
        how = _lookalike_info("how_made")
        known = [s for s in [sign] + list(others) if s in how][:2]
        if len(known) == 2:
            return f"{known[0]}: {how[known[0]]}. {known[1]}: {how[known[1]]}."
    return ""


def _add_lookalike_hint(result, target_sign):
    if not isinstance(result, dict):
        return result
    tops = [t[0] for t in (result.get("top_predictions") or []) if t and t[1] >= 0.03]
    target = (target_sign or "").strip().upper()
    if target:
        # Teacher Mode: the learner's sign looked like another sign -> how the two differ
        if result.get("verdict") != "match":
            hint = _lookalike_hint(target, tops)
            if hint:
                result["lookalike_hint"] = hint
    elif tops:
        # Translation: how the recognised sign differs from the look-alike the AI also considered
        hint = _lookalike_hint(result.get("predicted_sign") or tops[0], tops,
                               unsure=not result.get("predicted_sign"))
        if hint:
            result["lookalike_hint"] = hint
    return result


def _predict_from_features(features, hand_flags, target_sign, diag):
    result = _add_lookalike_hint(_predict_from_features_inner(features, hand_flags, target_sign, diag), target_sign)
    matched = isinstance(result, dict) and result.get("verdict") == "match"
    if diag.get("framing_problem") and isinstance(result, dict) and not matched:
        result["framing_hint"] = FRAMING_HINT
        if result.get("no_hands_detected") or result.get("status") == "unrecognized":
            result["feedback_speech"] = "I can't see your hands. Sit back so the camera shows you down to your waist."
            result["explanation"] = FRAMING_HINT
    return result


_demo_signs_cache = None


def _demo_signs():
    """The demo vocabulary (models_robust/demo_signs.json): the signs the model reads most
    reliably. Measured on unseen test signers: all 100 signs 82% top-1, these 35 only 92%."""
    global _demo_signs_cache
    if _demo_signs_cache is None:
        try:
            names = json.load(open(MODEL_DIR / "demo_signs.json", encoding="utf-8"))["signs"]
        except Exception:
            names = []
        _demo_signs_cache = [n for n in names if n in classes]
    return _demo_signs_cache


def _vocab_indices(vocab):
    if (vocab or "").lower() != "demo":
        return None
    names = _demo_signs()
    return [classes.index(n) for n in names] if names else None


# A sign outside the demo list still wins when the full model is at least this sure of it.
# Measured on unseen test signers: demo signs stay 92% right, and the other 65 signs go from
# 0% (hard filter - e.g. a learner's LOVE at 77% was hidden) to 59% right.
VOCAB_OUTSIDE_MIN = 0.70


def _apply_vocab(probs, idx):
    """Prefer the demo signs: other signs' probability is removed and the rest rescaled,
    unless the full model's top sign is outside the list and very likely (>= 70%)."""
    if idx is None:
        return probs
    top = int(np.argmax(probs))
    if top not in idx and float(probs[top]) >= VOCAB_OUTSIDE_MIN:
        return probs
    masked = np.zeros_like(probs)
    masked[idx] = probs[idx]
    total = float(masked.sum())
    return masked / total if total > 0 else probs


def _predict_from_features_inner(features, hand_flags, target_sign, diag):
    """Everything after landmark extraction for ONE sign. Shared by the upload path
    (/api/predict_video) and the live path (/api/stream/...), so both score identically."""
    diag["frames_analyzed"] = len(features)
    diag["frames_with_hands"] = int(sum(bool(h) for h in hand_flags))
    # Frames where shoulders were not found are all zeros (cannot be normalised); many of
    # these means the learner is framed too close or too low compared with the dataset.
    diag["frames_with_pose"] = int(sum(1 for v in features if np.any(v[:99] != 0)))

    if not any(hand_flags) or sum(hand_flags) < 3 or len(features) < 4:
        diag["stage"] = "no_hands"
        return {
            "status": "unrecognized",
            "predicted_sign": None,
            "confidence": 0.0,
            "is_correct": False,
            "feedback_speech": "I couldn't recognize your sign. Please try again.",
            "explanation": "No hands were detected in front of the camera.",
            "what_to_improve": "Make sure your hands are visible to the webcam in good lighting.",
            "corrections": [],
            "no_hands_detected": True,
            "top_predictions": [],
            "feedback": {
                "status": "unrecognized",
                "is_correct": False,
                "feedback_speech": "I couldn't recognize your sign. Please try again.",
                "explanation": "No hands detected.",
                "what_to_improve": "Make sure your hands are clearly in view."
            }
        }

    # 1. Motion and Anatomical Analysis
    raw_array = np.array(features, dtype=np.float32)
    observations = analyze_motion_sequence(raw_array)
    diag["observed"] = {
        "location": observations.get("location"),
        "mean_wrist_y": round(float(observations.get("mean_y", 0.0)), 3),
        "hands_count": observations.get("hands_count"),
    }

    lh = raw_array[:, 99:162].reshape(-1, 21, 3)
    rh = raw_array[:, 162:225].reshape(-1, 21, 3)
    lh_disp = float(np.sum(np.linalg.norm(np.diff(lh[:, 0, :], axis=0), axis=1))) if np.any(lh != 0) else 0.0
    rh_disp = float(np.sum(np.linalg.norm(np.diff(rh[:, 0, :], axis=0), axis=1))) if np.any(rh != 0) else 0.0
    total_motion = max(lh_disp, rh_disp)
    diag["motion"] = round(total_motion, 4)
    diag["motion_threshold"] = 0.25

    # If hands are stationary / holding still without signing movement:
    if total_motion < 0.25:
        diag["stage"] = "too_stationary"
        return {
            "status": "unrecognized",
            "predicted_sign": None,
            "confidence": 0.0,
            "is_correct": False,
            "feedback_speech": "I couldn't recognize your sign. Please try again.",
            "explanation": "Hand movement was too stationary to recognize an active ASL sign.",
            "what_to_improve": "Perform the movement of the sign smoothly in front of the camera.",
            "corrections": [],
            "no_hands_detected": False,
            "top_predictions": [],
            "feedback": {
                "status": "unrecognized",
                "is_correct": False,
                "feedback_speech": "I couldn't recognize your sign. Please try again.",
                "explanation": "Hand movement was too stationary.",
                "what_to_improve": "Perform the sign with active movement."
            }
        }

    # 2. Resample gesture motion to exact 32 frames for GRU model
    seq = resample_sequence(features, length=32)
    tensor_in = torch.from_numpy(seq).unsqueeze(0).to(device)

    if model is not None:
        with torch.no_grad():
            logits = model(tensor_in)
            probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
    else:
        probs = np.ones(len(classes), dtype=np.float32) / len(classes)
    if not target_sign:                                  # Translation Mode demo vocabulary
        probs = _apply_vocab(probs, _vocab_indices(diag.get("vocab")))

    top_indices = np.argsort(probs)[::-1][:3]
    top_predictions = [[classes[i], float(probs[i])] for i in top_indices]

    pred_idx = int(top_indices[0])
    pred_sign = classes[pred_idx]
    confidence = float(probs[pred_idx])
    second_conf = float(probs[top_indices[1]]) if len(top_indices) > 1 else 0.0
    margin = confidence - second_conf
    diag["confidence"] = round(confidence, 4)
    diag["margin"] = round(margin, 4)
    diag["top_predictions"] = [[n, round(p, 4)] for n, p in top_predictions]

    # Teacher Mode: the learner told us which sign they are practising. Grade against
    # that sign (its probability and rank) instead of only the model's single top guess.
    target_upper = (target_sign or "").strip().upper()
    if target_upper and target_upper in classes:
        return _grade_against_target(probs, target_upper, observations, diag, seq32=seq)

    # 3. Handle Unrecognized Signs Correctly:
    # If the AI cannot recognize the sign with sufficient certainty, do NOT invent a sign!
    if confidence < TRANSLATE_MIN_PROB:
        diag["stage"] = "low_confidence"
        return {
            "status": "unrecognized",
            "predicted_sign": None,
            "confidence": confidence,
            "is_correct": False,
            "feedback_speech": "I couldn't recognize your sign. Please try again.",
            "explanation": "The AI could not recognize this sign with sufficient confidence.",
            "what_to_improve": "Try performing the sign more slowly and clearly in front of the camera.",
            "corrections": [],
            "no_hands_detected": False,
            "top_predictions": top_predictions,
            "feedback": {
                "status": "unrecognized",
                "is_correct": False,
                "feedback_speech": "I couldn't recognize your sign. Please try again.",
                "explanation": "Sign was not recognized with sufficient certainty.",
                "what_to_improve": "Perform the sign clearly in front of the camera."
            }
        }

    diag["stage"] = "recognized"
    # 4. Generate Genuine Actionable AI Teacher Guidance
    feedback = evaluate_sign_and_generate_feedback(
        predicted_sign=pred_sign,
        target_sign_candidate=target_sign,
        observations=observations
    )

    # asl_knowledge only has rules for the original 25 signs; for the 75 added signs it returns
    # a short dict without status/explanation (that crashed Translation Mode with KeyError).
    is_correct = bool(feedback.get("is_correct", True))
    return {
        "status": feedback.get("status", "correct" if is_correct else "needs_correction"),
        "predicted_sign": pred_sign,
        "confidence": confidence,
        "is_correct": is_correct,
        "feedback_speech": feedback.get("feedback_speech", f"{pred_sign}."),
        "explanation": feedback.get("explanation", f"The AI's top guess was {pred_sign} ({confidence:.0%})."),
        "what_to_improve": feedback.get("what_to_improve", ""),
        "corrections": feedback.get("corrections", []),
        "observations": observations,
        "top_predictions": top_predictions,
        "no_hands_detected": False,
        "feedback": feedback
    }

# ---------------------------------------------------------------------------
# Target-aware grading for Teacher Mode.
# Thresholds checked on the signer-independent splits of both models:
#   25-sign model, test (321 clips):  target -> match 67%, close 6%;  other sign -> false match 1.3%, false close 0.8%
#   100-sign model, val (376 clips):  target -> match 66.5%, close 7.2%; other sign -> false match 0.30%, false close 0.27%
#   100-sign model, test (1254 clips): target -> match 58.1%, close 7.7%; other sign -> false match 0.38%, false close 0.32%
#   robust model, test (1254 clips):   target -> match 74.2%, close 14.0%; other sign -> false match 0.09%, false close 0.25%
# The rule-based checks in asl_knowledge flag 17% of CORRECT native signing (e.g. WATER
# 9/12, HELP 9/13), so they are returned as hints and never decide correctness.
# ---------------------------------------------------------------------------
MATCH_MIN_PROB = 0.45     # target is the top guess with at least this probability
CLOSE_MIN_PROB = 0.10     # target is in the top 3 with at least this probability
UNCLEAR_MAX_PROB = 0.38   # below this, the model has no confident guess at all
# Translator only (no target sign). Trial 2026-12-16: lowered from 0.38 because live signing
# came out "unclear" about half the time. Expect more wrong words in exchange. To undo, set
# this back to UNCLEAR_MAX_PROB (or restore main.py.pre_lower_threshold.bak).
TRANSLATE_MIN_PROB = 0.25

CONFUSION_PATH = MODEL_DIR / "confusion_matrix.csv"
_reliability_cache = None


def _sign_reliability():
    """Per-sign accuracy on the held-out test split and the signs it is most often
    mistaken for, read from models/confusion_matrix.csv (rows = true sign)."""
    global _reliability_cache
    if _reliability_cache is not None:
        return _reliability_cache
    out = {}
    try:
        with open(CONFUSION_PATH, "r", encoding="utf-8", newline="") as f:
            reader = csv.reader(f)
            header = next(reader)[1:]
            for row in reader:
                true_sign, counts = row[0], [int(c) for c in row[1:]]
                total = sum(counts)
                if not total:
                    continue
                correct = counts[header.index(true_sign)]
                acc = correct / total
                confused = sorted(
                    ((header[j], c) for j, c in enumerate(counts) if header[j] != true_sign and c > 0),
                    key=lambda kv: -kv[1],
                )[:2]
                out[true_sign] = {
                    "level": "high" if acc >= 0.75 else "medium" if acc >= 0.5 else "low",
                    "test_correct": correct,
                    "test_total": total,
                    "often_confused_with": [name for name, _ in confused],
                }
    except Exception as exc:
        print(f"[AI] Could not read confusion matrix: {exc}")
    _reliability_cache = out
    return out


_coaching_cache = None


def _coaching_profiles():
    """Per-sign reference ranges (models_robust/sign_profiles.json), loaded once."""
    global _coaching_cache
    if _coaching_cache is None:
        # the loaded model's own profiles if it has them (models_robust_109), else models_robust
        path = MODEL_DIR / "sign_profiles.json"
        if not path.exists():
            path = PARENT / "models_robust" / "sign_profiles.json"
        try:
            _coaching_cache = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            _coaching_cache = {}
    return _coaching_cache


def coaching_tips(seq32, sign, profiles):
    sys.path.insert(0, str(PARENT / "expansion_100"))
    from sign_profiles import coaching_tips as _tips
    return _tips(seq32, sign, profiles)


def _grade_against_target(probs, target, observations, diag, seq32=None):
    order = [int(i) for i in np.argsort(probs)[::-1]]
    target_idx = classes.index(target)
    rank = order.index(target_idx) + 1
    p_target = float(probs[target_idx])
    top_sign, top_prob = classes[order[0]], float(probs[order[0]])
    alternatives = [[classes[i], float(probs[i])] for i in order[:3]]

    if rank == 1 and p_target >= MATCH_MIN_PROB:
        verdict = "match"
    elif rank <= 3 and p_target >= CLOSE_MIN_PROB:
        verdict = "close"
    elif top_prob < UNCLEAR_MAX_PROB:
        verdict = "unclear"
    else:
        verdict = "different"

    reliability = _sign_reliability().get(target)
    hints = []
    if verdict != "match":
        # Data-driven tips: compare this attempt with how the dataset's training signers
        # perform the target sign (expansion_100/sign_profiles.py). They cover all 100 signs.
        # The older hand-written rules (asl_knowledge) flagged 17% of correct signing and
        # exist for only 25 signs, so they are used only if no profile is available.
        profiles = _coaching_profiles()
        if profiles and seq32 is not None:
            try:
                hints = coaching_tips(seq32, target, profiles)
            except Exception as exc:
                print(f"[AI] coaching tips failed: {exc}", flush=True)
        elif target in ASL_SIGN_RULES:
            rule_fb = evaluate_sign_and_generate_feedback(
                predicted_sign=target, target_sign_candidate=target, observations=observations
            )
            hints = rule_fb.get("corrections", [])

    if verdict == "match":
        speech = f"That looks like {target}. Nice work."
        explanation = f"The AI's top guess was {target} ({p_target:.0%})."
        status = "correct"
    elif verdict == "close":
        # Counted as a PASS ("good"): on unseen test signers this accepts 88% of correct
        # signing (vs 74% for first-guess only) while a different sign is accepted 0.34%.
        ahead = [name for name, _ in alternatives if name != target][: rank - 1]
        ahead_text = " and ".join(ahead)
        speech = f"Good. That is recognizable as {target}. Check the tips to make it clearer."
        explanation = f"{target} was the AI's guess number {rank} ({p_target:.0%}), behind {ahead_text}."
        status = "close"
    elif verdict == "different":
        speech = f"That looked more like {top_sign} than {target}. Watch the example and try again."
        explanation = f"The AI's top guess was {top_sign} ({top_prob:.0%}); {target} was only {p_target:.0%}."
        status = "needs_correction"
    else:
        speech = "The AI couldn't tell which sign that was. Try again a little slower, with your hands in view."
        explanation = f"No sign was above {UNCLEAR_MAX_PROB:.0%}. {target} was {p_target:.0%}."
        status = "unrecognized"

    diag["stage"] = f"target_{verdict}"
    diag["target_rank"] = rank
    diag["target_prob"] = round(p_target, 4)

    return {
        "status": status,
        "verdict": verdict,
        "target_sign": target,
        "target_probability": p_target,
        "target_rank": rank,
        "predicted_sign": top_sign if verdict != "unclear" else None,
        "confidence": top_prob,
        "is_correct": verdict in ("match", "close"),
        "passed": verdict in ("match", "close"),
        "level": {"match": "excellent", "close": "good"}.get(verdict, "try_again"),
        "feedback_speech": speech,
        "explanation": explanation,
        "what_to_improve": "",
        "corrections": hints,
        "observations": observations,
        "top_predictions": alternatives,
        "reliability": reliability,
        "no_hands_detected": False,
    }


# ---------------------------------------------------------------------------
# Continuous (multi-sign) recognition, used by BOTH Translation and Teacher Mode.
# See backend/continuous.py for the method and its measured accuracy.
# ---------------------------------------------------------------------------
from continuous import SegmenterConfig, recognise_sequence, render_english, align_to_target, segment, squeeze_holds

HANDS_CUT_OFF_HINT = ("Your hands are leaving the bottom of the camera picture, so I can't see the signs "
                      "you make at chest level. Move back or tilt the camera down until your waist is visible.")


def _hands_cut_off(features, fps, window_s=2.0, frac=0.8, raised_y=1.0):
    """True when, over the last window_s, a hand was raised to signing height (body tracker
    wrist above raised_y shoulder widths below the shoulders) but the hand tracker could not
    find it - in live attempts that happened when the hands went below the picture edge.
    Tuned: fires on all 4 of the learner's failed live sessions, 0.8% of dataset clips."""
    n = int(round(window_s * fps))
    if len(features) < n:
        return False
    x = np.asarray(features[-n:], np.float32)
    flag = np.zeros(n, bool)
    for wrist, hand in ((15, slice(99, 162)), (16, slice(162, 225))):
        pose_seen = np.abs(x[:, wrist * 3: wrist * 3 + 3]).sum(1) > 0
        hand_seen = np.abs(x[:, hand]).sum(1) > 0
        flag |= pose_seen & (x[:, wrist * 3 + 1] < raised_y) & ~hand_seen
    return float(flag.mean()) >= frac

SEQUENCE_TARGET_FPS = 15.0     # the training landmarks used every 2nd frame of ~30 fps video
SEQUENCE_MAX_SECONDS = 20.0
SEQUENCE_MIN_FPS = 8.0         # below this, warn the learner that results may be unreliable


def _classify32(seq32: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        x = torch.from_numpy(seq32.astype(np.float32)).unsqueeze(0).to(device)
        return torch.softmax(model(x), dim=1)[0].cpu().numpy()


def _run_predict_sequence(contents: bytes, duration_ms: Optional[float], target: List[str], diag: dict):
    if model is None:
        load_ai_model()
    if model is None or not classes:
        diag["stage"] = "model_unavailable"
        return {"status": "error", "message": "The AI model is not loaded on the server.", "segments": []}

    temp_path = PARENT / f"temp_seq_{os.getpid()}_{len(contents)}.webm"
    temp_path.write_bytes(contents)
    cap = cv2.VideoCapture(str(temp_path))
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    try:
        temp_path.unlink()
    except Exception:
        pass

    seconds = (duration_ms or 0) / 1000.0
    if seconds <= 0:
        seconds = len(frames) / 30.0
    fps_in = len(frames) / seconds if seconds > 0 else 30.0
    step = max(1, int(round(fps_in / SEQUENCE_TARGET_FPS)))
    frames = frames[::step][: int(SEQUENCE_MAX_SECONDS * SEQUENCE_TARGET_FPS)]
    eff_fps = fps_in / step
    diag.update({"frames": len(frames), "seconds": round(seconds, 2), "fps_used": round(eff_fps, 1)})

    if not frames:
        diag["stage"] = "no_frames"
        return {"status": "no_frames", "segments": [], "sentence": "", "signs": []}

    h0, w0 = frames[0].shape[:2]
    diag["frame_size"] = f"{w0}x{h0}"
    features, hands, out = [], [], []
    with _fresh_holistic() as h:
        for frame in frames:
            res = h.process(cv2.cvtColor(_match_training_aspect(frame), cv2.COLOR_BGR2RGB))
            vec, hf = frame_features(res)
            features.append(vec)
            hands.append(hf)
            out.append(_wrists_out_of_view(res))
    framing_problem = _framing_summary(hands, out, diag)
    result = _sequence_from_features(features, eff_fps, target, diag)
    if framing_problem:
        result.setdefault("warnings", []).insert(0, FRAMING_HINT)
        result["framing_hint"] = FRAMING_HINT
    _save_attempt(features, "sentence", ",".join(target), eff_fps, result)
    return result


def _sequence_from_features(features, eff_fps, target, diag):
    """Everything after landmark extraction for a SENTENCE. Shared by the upload path
    (/api/predict_sequence) and the live path (/api/stream/...)."""
    features = np.array(features, dtype=np.float32)
    if len(features) == 0:
        diag["stage"] = "no_frames"
        return {"status": "no_frames", "segments": [], "sentence": "", "signs": [], "warnings": []}
    cfg = SegmenterConfig(fps=eff_fps)
    segs = recognise_sequence(features, _classify32, classes, cfg,
                              min_confidence=UNCLEAR_MAX_PROB if target else TRANSLATE_MIN_PROB)
    for s in segs:
        s.pop("probs", None)
    signs = [s["sign"] for s in segs]
    diag["segments"] = [[s["sign"], round(s["confidence"], 3), s["start_s"], s["end_s"]] for s in segs]

    warnings = []
    if eff_fps < SEQUENCE_MIN_FPS:
        # The model learned from ~15 frames per second; far fewer frames means each sign is
        # only a few frames long and results get much less reliable.
        warnings.append(
            f"Your camera recorded only {eff_fps:.0f} frames per second (about 15 are needed). "
            "Results may be unreliable: add more light, close other apps, or keep this tab in front."
        )
    result = {
        "status": "ok" if segs else "no_signs",
        "warnings": warnings,
        "kind": "sentence" if len(segs) > 1 else "single" if segs else "none",
        "segments": segs,
        "signs": signs,
        "sentence": render_english(signs),
        "gloss": " ".join(s if s else "?" for s in signs),
    }
    if target:
        result["alignment"] = align_to_target(target, segs, close_min_prob=CLOSE_MIN_PROB)
        result["reliability"] = {t: _sign_reliability().get(t) for t in target}
    diag["stage"] = result["status"]
    return result


@app.post("/api/predict_sequence")
async def predict_sequence(
    video: UploadFile = File(...),
    duration_ms: Optional[float] = Form(None),
    target_sentence: Optional[str] = Form(None),
):
    """Recognise one or more signs performed with short pauses between them.
    target_sentence (Teacher Mode): signs separated by commas, e.g. "ME,WANT,WATER"."""
    contents = await video.read()
    target = [t.strip().upper() for t in (target_sentence or "").split(",") if t.strip()]
    unknown = [t for t in target if t not in classes]
    if unknown:
        raise HTTPException(status_code=400, detail=f"Not supported by the current model: {', '.join(unknown)}")
    diag = {"target_sentence": target}
    loop = asyncio.get_running_loop()
    try:
        result = await loop.run_in_executor(inference_executor, _run_predict_sequence, contents, duration_ms, target, diag)
    except Exception as exc:
        traceback.print_exc()
        diag["stage"] = "server_error"
        result = {"status": "error", "message": f"{type(exc).__name__}: {exc}", "segments": []}
    result = _to_jsonable(result)
    result["diagnostics"] = _to_jsonable(diag)
    print("[predict_sequence] " + json.dumps(result["diagnostics"], default=str), flush=True)
    return result


# ---------------------------------------------------------------------------
# Live analysis: the browser sends JPEG frames (~15 per second) WHILE the learner signs,
# and each frame is tracked as soon as it arrives. When recording stops, only scoring is
# left, so the result comes back almost immediately instead of after 1.5 s (one sign) or
# several seconds (a sentence). Frames are tracked in order with one fresh Holistic per
# attempt on the single inference thread, exactly like the upload path.
# ---------------------------------------------------------------------------
import time as _time
import uuid as _uuid

STREAM_IDLE_SECONDS = 120
_streams = {}


def _stream_cleanup_locked():
    now = _time.time()
    for sid in [s for s, st in _streams.items() if now - st["last"] > STREAM_IDLE_SECONDS]:
        for key in ("holistic", "palm"):
            try:
                if _streams[sid].get(key) is not None:
                    _streams[sid][key].close()
            except Exception:
                pass
        _streams.pop(sid, None)


def _stream_open(sid, live=False, fps=15.0, vocab=None):
    _stream_cleanup_locked()
    _streams[sid] = {"holistic": _fresh_holistic(), "features": [], "hands": [], "out": [],
                     "frame_size": None, "last": _time.time(),
                     "live": live, "fps": fps, "emitted_until": 0, "words": [],
                     "vocab_idx": _vocab_indices(vocab)}


LIVE_MAX_SECONDS = 180


def _live_signing_now(st):
    """True while a sign is in progress (hands up and not yet emitted) - the page shows
    'Recognizing...' then."""
    feats = st["features"]
    if len(feats) < 2:
        return False
    recent = np.asarray(feats[-3:], np.float32)
    return bool(np.any(np.abs(recent[:, 99:225]).sum(axis=1) > 0))


def _live_new_words(st, final=False):
    """Continuous translation: find signs that have FINISHED (hands lowered afterwards) in the
    frames received so far, classify each like a dataset clip (rest - sign - rest), and
    return the ones not reported before, in order. With final=True the last sign is
    reported even if the hands were not lowered yet."""
    feats = np.asarray(st["features"], np.float32)
    if len(feats) < 4:
        return []
    fps = st["fps"]
    cfg = SegmenterConfig(fps=fps)
    gap = max(1, int(round(cfg.min_gap_s * fps)))
    ctx = int(round(cfg.context_s * fps))
    words = []
    for s in segment(feats, cfg):
        if s.active_start < st["emitted_until"]:
            continue
        finished = final or (s.active_end + max(gap, ctx) <= len(feats))
        if not finished:
            break
        # slow signing / holding the last hand shape -> squeeze the still stretches first
        probs = _classify32(resample_sequence(squeeze_holds(feats[s.start:s.end], fps), 32))
        probs = _apply_vocab(probs, st.get("vocab_idx"))
        order = np.argsort(probs)[::-1]
        p = float(probs[order[0]])
        words.append({
            "sign": classes[int(order[0])] if p >= TRANSLATE_MIN_PROB else None,
            "confidence": p,
            "top_predictions": [[classes[int(i)], float(probs[i])] for i in order[:3]],
            "hint": _lookalike_hint(classes[int(order[0])], [classes[int(i)] for i in order[1:3] if probs[i] >= 0.03],
                                    unsure=p < TRANSLATE_MIN_PROB),
            "start_s": round(s.active_start / fps, 2),
            "end_s": round(s.active_end / fps, 2),
        })
        st["emitted_until"] = s.active_end
    st["words"].extend(words)
    return words


def _hand_points(res, frame_shape, padded_shape):
    """Hand landmarks of one frame as [x, y] fractions of the ORIGINAL camera picture, so the
    page can draw the skeleton without running its own (CPU-heavy) hand tracker."""
    h, w = frame_shape[:2]
    ph, pw = padded_shape[:2]
    left, top = (pw - w) // 2, (ph - h) // 2
    out = {}
    for name, lm in (("left", getattr(res, "left_hand_landmarks", None)),
                     ("right", getattr(res, "right_hand_landmarks", None))):
        if lm is not None:
            out[name] = [[round((p.x * pw - left) / w, 4), round((p.y * ph - top) / h, 4)] for p in lm.landmark]
    return out


def _palm_tracker():
    """MediaPipe's standalone hand tracker (finds the palm in the picture itself). Used only
    as a backup when the body tracker (Holistic) shows a raised arm but misses its hand."""
    os.environ["MEDIAPIPE_DISABLE_GPU"] = "1"
    import mediapipe as mp
    return mp.solutions.hands.Hands(static_image_mode=False, max_num_hands=2, model_complexity=1,
                                    min_detection_confidence=0.4, min_tracking_confidence=0.4)


class _MergedResults:
    def __init__(self, res):
        self.pose_landmarks = res.pose_landmarks
        self.left_hand_landmarks = res.left_hand_landmarks
        self.right_hand_landmarks = res.right_hand_landmarks
        self.face_landmarks = getattr(res, "face_landmarks", None)


def _fill_missed_hands(st, res, rgb):
    """Learners' hands were found in only 24-34% of frames while raised (dataset: ~100%).
    When a pose wrist is raised and in the picture but Holistic has no hand for it, run the
    palm tracker and give each hand it finds to the nearest missing wrist. Only adds hands."""
    pl = getattr(res, "pose_landmarks", None)
    if pl is None:
        return res
    lm = pl.landmark
    sh_y = (lm[11].y + lm[12].y) / 2.0
    sh_w = max(abs(lm[11].x - lm[12].x), 1e-3)
    missing = {}
    for slot, idx, have in (("left_hand_landmarks", 15, res.left_hand_landmarks),
                            ("right_hand_landmarks", 16, res.right_hand_landmarks)):
        w = lm[idx]
        raised = (w.y - sh_y) / sh_w < 1.2
        in_view = 0.0 <= w.x <= 1.0 and 0.0 <= w.y <= 0.98
        if have is None and raised and in_view:
            missing[slot] = (w.x, w.y)
    if not missing:
        return res
    if st.get("palm") is None:
        st["palm"] = _palm_tracker()
    hr = st["palm"].process(rgb)
    if not hr.multi_hand_landmarks:
        return res
    out = _MergedResults(res)
    used = set()
    for slot, (wx, wy) in missing.items():
        best, best_d = None, 0.6 * sh_w + 0.05
        for i, hand in enumerate(hr.multi_hand_landmarks):
            if i in used:
                continue
            d = ((hand.landmark[0].x - wx) ** 2 + (hand.landmark[0].y - wy) ** 2) ** 0.5
            if d < best_d:
                best, best_d = i, d
        if best is not None:
            used.add(best)
            setattr(out, slot, hr.multi_hand_landmarks[best])
            st["palm_added"] = st.get("palm_added", 0) + 1
    return out


def _stream_add(sid, jpegs, client_fps=None):
    st = _streams.get(sid)
    if st is None:
        return None
    points = {}
    t0 = _time.perf_counter()
    for data in jpegs:
        frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            continue
        if st["frame_size"] is None:
            st["frame_size"] = f"{frame.shape[1]}x{frame.shape[0]}"
        padded = _match_training_aspect(frame)
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        res = _fill_missed_hands(st, st["holistic"].process(rgb), rgb)
        vec, hands = frame_features(res)
        st["features"].append(vec)
        st["hands"].append(hands)
        st["out"].append(_wrists_out_of_view(res))
        points = _hand_points(res, frame.shape, padded.shape)
    st["last"] = _time.time()
    # Timing for the log: tracking cost per frame vs. the time available per frame
    st["proc_s"] = st.get("proc_s", 0.0) + (_time.perf_counter() - t0)
    st["proc_n"] = st.get("proc_n", 0) + len(jpegs)
    if st.get("live") and st["proc_n"] >= 60:
        print(f"[live] {st['proc_s'] / st['proc_n'] * 1000:.0f} ms tracking per frame, page sends "
              f"{st['fps']:.1f} frames/s (budget {1000 / max(st['fps'], 1):.0f} ms), hands seen "
              f"{np.mean(st['hands'][-60:]):.0%} of the last 60 (backup tracker added {st.get('palm_added', 0)})", flush=True)
        st["palm_added"] = 0
        st["proc_s"], st["proc_n"] = 0.0, 0
    if st.get("live"):
        # The page reports the rate it really captures at (a busy laptop captures fewer frames
        # than asked); sign timing (pauses, holds) is measured in frames, so it must match.
        if client_fps and 3.0 <= client_fps <= 30.0:
            st["fps"] = 0.7 * st["fps"] + 0.3 * float(client_fps)
        if len(st["features"]) > LIVE_MAX_SECONDS * st["fps"]:
            return {"frames": len(st["features"]), "words": [], "full": True}
        cut = _hands_cut_off(st["features"], st["fps"])
        st["cut_off_seen"] = st.get("cut_off_seen", False) or cut
        return {"frames": len(st["features"]), "words": _live_new_words(st), "hands_cut_off": cut,
                "hand_points": points, "signing": _live_signing_now(st)}
    return len(st["features"])


ATTEMPTS_DIR = PARENT / "live_attempts"


def _save_attempt(features, mode, target, fps, result):
    """Keep the tracked landmark NUMBERS of each live attempt (no video, no images) so
    recognition problems can be compared with the dataset later. Local only."""
    try:
        ATTEMPTS_DIR.mkdir(exist_ok=True)
        name = _time.strftime("%Y%m%d-%H%M%S") + f"-{mode}-{(target or 'none').replace(' ', '_').replace(',', '+')}.npz"
        top = result.get("top_predictions") or []
        np.savez_compressed(ATTEMPTS_DIR / name, features=np.asarray(features, np.float32), mode=mode,
                            target=target or "", fps=fps, top=json.dumps(top, default=str),
                            stage=str(result.get("verdict") or result.get("status") or ""))
    except Exception as exc:
        print(f"[AI] could not save attempt: {exc}", flush=True)


def _stream_finish(sid, mode, target_sign, target, fps, diag):
    result = _stream_finish_inner(sid, mode, target_sign, target, fps, diag)
    return result


def _stream_finish_inner(sid, mode, target_sign, target, fps, diag):
    st = _streams.pop(sid, None)
    if st is None:
        diag["stage"] = "unknown_stream"
        return {"status": "error", "message": "This recording session expired. Please try again."}
    for key in ("holistic", "palm"):
        try:
            if st.get(key) is not None:
                st[key].close()
        except Exception:
            pass
    if model is None:
        load_ai_model()
    diag.update({"live": True, "frame_size": st["frame_size"], "fps_used": round(fps, 1)})
    diag["framing_problem"] = _framing_summary(st["hands"], st["out"], diag)
    if st.get("live"):
        # Continuous translation stopped: report the last sign even if the hands are still up
        final_words = _live_new_words(st, final=True)
        signs = [w["sign"] for w in st["words"]]
        diag.update({"frames": len(st["features"]), "stage": "live_stopped",
                     "segments": [[w["sign"], round(w["confidence"], 3), w["start_s"], w["end_s"]] for w in st["words"]]})
        res = {"status": "ok", "words": final_words, "all_words": st["words"],
               "sentence": render_english(signs), "warnings": []}
        diag["hands_cut_off_seen"] = st.get("cut_off_seen", False)
        if diag["framing_problem"] or st.get("cut_off_seen"):
            res["warnings"].append(HANDS_CUT_OFF_HINT)
            res["framing_hint"] = HANDS_CUT_OFF_HINT
        _save_attempt(st["features"], "live", "", fps, {"status": "ok", "top_predictions": []})
        return res
    if mode == "teach":
        # "Teach the AI": keep the landmark numbers as one of her own examples of target_sign
        sign = (target_sign or "").strip().upper()
        diag.update({"frames": len(st["features"]), "target_sign": sign})
        if sign not in classes:
            diag["stage"] = "teach_unknown_sign"
            return {"status": "error", "message": f"Unknown sign: {sign}"}
        hands_seen = int(sum(bool(h) for h in st["hands"]))
        try:
            sid = personal.save_sample(PERSONAL_SAMPLES_DIR, sign, np.asarray(st["features"], np.float32), fps)
        except ValueError:
            diag["stage"] = "teach_no_hands"
            return {"status": "no_hands", "hands_frames": hands_seen,
                    "message": "I couldn't see your hand. Keep both hands in the picture and try again."}
        diag["stage"] = "teach_saved"
        return {"status": "saved", "id": sid, "sign": sign, "hands_frames": hands_seen,
                "frames": len(st["features"])}
    if mode == "sentence":
        diag["frames"] = len(st["features"])
        res = _sequence_from_features(st["features"], fps, target, diag)
        if diag["framing_problem"]:
            res.setdefault("warnings", []).insert(0, FRAMING_HINT)
            res["framing_hint"] = FRAMING_HINT
        _save_attempt(st["features"], "sentence", ",".join(target), fps, res)
        return res
    diag["target_sign"] = target_sign
    if len(st["features"]) == 0:
        diag["stage"] = "no_frames_decoded"
        return {"status": "unrecognized", "predicted_sign": None, "confidence": 0.0, "is_correct": False,
                "feedback_speech": "I couldn't see anything from the camera. Please try again.",
                "explanation": "No camera frames arrived.", "corrections": [], "no_hands_detected": True,
                "top_predictions": []}
    # Training clips were every 2nd frame of ~30 fps video (~15 fps) resampled to 32 frames;
    # live frames arrive at ~15 fps, so they are used as they are and resampled the same way.
    res = _predict_from_features(st["features"], st["hands"], target_sign, diag)
    _save_attempt(st["features"], "sign", target_sign, fps, res)
    return res


@app.post("/api/stream/start")
async def stream_start(live: bool = False, fps: float = 15.0, vocab: Optional[str] = None):
    sid = _uuid.uuid4().hex
    # Opened on its own worker: on the inference worker it waited behind frames still queued
    # from another session and the page gave up (5 s) - "Couldn't start live translation".
    await asyncio.get_running_loop().run_in_executor(session_executor, _stream_open, sid, live, fps, vocab)
    return {"session": sid}


@app.post("/api/stream/{sid}/frames")
async def stream_frames(sid: str, frames: List[UploadFile] = File(...), fps: Optional[float] = Form(None)):
    data = [await f.read() for f in frames]
    n = await asyncio.get_running_loop().run_in_executor(inference_executor, _stream_add, sid, data, fps)
    if n is None:
        raise HTTPException(status_code=404, detail="Unknown or expired session")
    return n if isinstance(n, dict) else {"frames": n}


@app.post("/api/stream/{sid}/finish")
async def stream_finish(
    sid: str,
    mode: str = Form("sign"),
    target_sign: Optional[str] = Form(None),
    target_sentence: Optional[str] = Form(None),
    fps: float = Form(15.0),
    vocab: Optional[str] = Form(None),
):
    target = [t.strip().upper() for t in (target_sentence or "").split(",") if t.strip()]
    unknown = [t for t in target if t not in classes]
    if unknown:
        raise HTTPException(status_code=400, detail=f"Not supported by the current model: {', '.join(unknown)}")
    diag = {"mode": mode, "target_sentence": target} if mode == "sentence" else {}
    if vocab:
        diag["vocab"] = vocab
    try:
        result = await asyncio.get_running_loop().run_in_executor(
            inference_executor, _stream_finish, sid, mode, target_sign, target, fps, diag)
    except Exception as exc:
        traceback.print_exc()
        diag["stage"] = "server_error"
        result = {"status": "error", "message": f"{type(exc).__name__}: {exc}", "segments": []}
    result = _to_jsonable(result)
    result["diagnostics"] = _to_jsonable(diag)
    tag = "predict_sequence" if mode == "sentence" else "predict_video"
    print(f"[{tag}] " + json.dumps(result["diagnostics"], default=str), flush=True)
    return result


PRACTICE_SENTENCES = [
    # Built only from supported signs. Word order follows simple ASL gloss order
    # (time first, question sign last); these are practice sequences, not grammar lessons.
    ["ME", "WANT", "WATER"],
    ["ME", "NEED", "HELP"],
    ["THANK YOU", "FRIEND"],
    ["MY", "MOTHER", "SICK"],
    ["YOU", "DEAF"],
    ["ME", "HUNGRY", "NOW"],
    ["BATHROOM", "WHERE"],
    ["YOU", "NAME", "WHAT"],
    ["TOMORROW", "ME", "GO", "SCHOOL"],
    ["ME", "LIKE", "COFFEE"],
    ["ME", "LEARN", "SIGN"],
    ["SORRY", "ME", "TIRED"],
    ["MY", "FATHER", "WORK", "HOSPITAL"],
    ["YOU", "UNDERSTAND"],
    ["HELLO", "FRIEND"],
    ["PLEASE", "WAIT"],
    # Usable with the original 25-sign model too
    ["PLEASE", "HELP"],
    ["DRINK", "WATER"],
    ["MOTHER", "WORK"],
    ["THANK YOU", "MOTHER"],
]


SIGN_CATEGORIES = {}
for _group, _names in {
    # original 25 (same groups as the frontend Learn page)
    "Greetings": ["HELLO", "THANK YOU", "PLEASE", "SORRY"],
    "Basic Responses": ["YES", "NO", "HELP"],
    "Questions": ["WHAT", "WHERE", "WHO", "WHY", "HOW", "WHEN"],
    "Needs": ["WANT", "NEED", "LIKE"],
    "Actions": ["EAT", "DRINK", "WATER", "GO", "FINISH",
                # added for the 100-sign model
                "HAVE", "LOVE", "KNOW", "UNDERSTAND", "LEARN", "SIGN", "COME", "STOP", "WAIT", "SEE",
                "MEET", "PLAY", "SLEEP", "READ", "WRITE", "FEEL", "THINK", "GIVE", "BUY", "CAN", "TELL",
                "ASK", "MAKE", "DRIVE",
                # added for the 109-sign model
                "DO"],
    "People & Places": ["MOTHER", "FAMILY", "DOCTOR", "SCHOOL", "WORK"],
    "People": ["ME", "YOU", "MY", "YOUR", "WE", "FRIEND", "FATHER", "BROTHER", "SISTER", "BABY",
               "TEACHER", "STUDENT", "DEAF", "HEARING",
               # added for the 109-sign model
               "HE", "HIS", "THEY", "US", "OUR", "MINE", "MYSELF", "YOURSELF"],
    "Feelings": ["GOOD", "BAD", "HAPPY", "SAD", "TIRED", "SICK", "HOT", "COLD", "HUNGRY", "FINE",
                 "NICE", "MORE", "AGAIN", "SLOW", "BUSY", "READY", "NOT"],
    "Time": ["NOW", "TODAY", "TOMORROW", "YESTERDAY", "MORNING", "NIGHT", "TIME", "LATER", "WEEK"],
    "Places & Things": ["HOME", "BATHROOM", "HOSPITAL", "CAR", "BOOK", "MILK", "COFFEE", "PHONE",
                        "MONEY", "NAME"],
}.items():
    for _n in _names:
        SIGN_CATEGORIES[_n] = _group


@app.get("/api/sign_catalog")
def get_sign_catalog():
    """Every sign the CURRENT model can recognise, with its group and whether a written
    guide exists. The frontend builds its sign lists from this."""
    clips = _load_reference_clips()
    return {
        "model_dir": MODEL_DIR.name,
        "demo_signs": _demo_signs(),          # Translation Mode's high-accuracy vocabulary
        "signs": [
            {
                "id": s,
                "category": SIGN_CATEGORIES.get(s, "Other"),
                "has_written_guide": s in ASL_SIGN_RULES,
                "reference_clips": len(clips.get(s, [])),
                "reliability": _sign_reliability().get(s),
            }
            for s in classes
        ],
    }


@app.get("/api/practice_sentences")
def get_practice_sentences():
    """Practice sentences whose every sign is supported by the model currently loaded."""
    usable = [s for s in PRACTICE_SENTENCES if all(w in classes for w in s)]
    return {"sentences": [{"signs": s, "text": render_english(s)} for s in usable]}


def _personal_report():
    try:
        return json.loads((PERSONAL_DIR / "report.json").read_text(encoding="utf-8"))
    except Exception:
        return None


@app.get("/api/personal/status")
def personal_status():
    using = active_weights is not None and Path(active_weights).parent == PERSONAL_DIR
    old_attempts, weak = personal.attempt_summary(ATTEMPTS_DIR)
    return {
        "samples": personal.list_samples(PERSONAL_SAMPLES_DIR),
        "old_attempts": old_attempts,
        "weak": weak,
        "training": personal_trainer.status(),
        "use_personal": personal.load_settings(PERSONAL_SETTINGS_PATH)["use_personal"],
        "using_personal": using,
        "personal_available": (PERSONAL_DIR / "best_model.pt").is_file(),
        "report": _personal_report(),
        "supported": MODEL_DIR.name == "models_robust_109",
    }


@app.delete("/api/personal/sample/{sample_id}")
def personal_delete_sample(sample_id: str):
    if not personal.delete_sample(PERSONAL_SAMPLES_DIR, sample_id):
        raise HTTPException(status_code=404, detail="Recording not found")
    return {"deleted": sample_id}


def _personal_trained(path):
    """Called by the training thread: a better personal model was saved -> switch to it."""
    if path is not None:
        personal.save_settings(PERSONAL_SETTINGS_PATH, {"use_personal": True})
        load_ai_model()


@app.post("/api/personal/train")
def personal_train():
    if MODEL_DIR.name != "models_robust_109":
        raise HTTPException(status_code=400, detail="Teaching works only with the 109-sign model.")
    sys.path.insert(0, str(PARENT / "expansion_100"))
    if not personal_trainer.start(PARENT, _personal_trained, model_dir_name=MODEL_DIR.name):
        st = personal_trainer.status()
        msg = "Training is already running." if st["state"] == "running" else st["message"]
        return {"started": False, "message": msg, "training": st}
    return {"started": True, "training": personal_trainer.status()}


@app.post("/api/personal/use")
def personal_use(use: bool = Form(...)):
    if use and not (PERSONAL_DIR / "best_model.pt").is_file():
        raise HTTPException(status_code=400, detail="There is no personal model yet. Teach the AI first.")
    personal.save_settings(PERSONAL_SETTINGS_PATH, {"use_personal": use})
    load_ai_model()
    return personal_status()


@app.get("/api/sign_reliability")
def get_sign_reliability():
    return _sign_reliability()


@app.post("/api/predict")
async def predict(
    frame: UploadFile = File(...),
    target_sign: Optional[str] = Form(None)
):
    global model, holistic, frame_buffer
    if model is None:
        load_ai_model()

    # Read uploaded image bytes
    contents = await frame.read()
    nparr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if img is None:
        return {
            "predicted_sign": "UNKNOWN",
            "confidence": 0.0,
            "no_hands_detected": True,
            "top_predictions": [],
            "feedback": None
        }

    # Convert BGR to RGB for MediaPipe
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = holistic.process(rgb)

    # Extract 225-dim normalized features
    vector, hands_found = frame_features(results)

    if not hands_found:
        frame_buffer.clear()
        return {
            "predicted_sign": "NO_HANDS",
            "confidence": 0.0,
            "no_hands_detected": True,
            "top_predictions": [],
            "feedback": {
                "sign": "NO_HANDS",
                "is_correct": False,
                "feedback_speech": "Raise your hands in front of the camera.",
                "corrections": ["Keep your hands within the camera frame."],
                "description": "Waiting for hands."
            }
        }

    # Append to rolling temporal buffer
    frame_buffer.append(vector)

    # Resample rolling buffer to 32 frames
    seq = resample_sequence(list(frame_buffer), length=32)
    tensor_in = torch.from_numpy(seq).unsqueeze(0).to(device)

    if model is not None:
        with torch.no_grad():
            logits = model(tensor_in)
            probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
    else:
        probs = np.ones(len(classes), dtype=np.float32) / len(classes)

    # Anatomical check on rolling buffer
    raw_array = np.array(list(frame_buffer), dtype=np.float32)
    observations = analyze_motion_sequence(raw_array)

    adj_probs = probs.copy()

    pred_idx = int(np.argmax(adj_probs))
    pred_sign = classes[pred_idx]
    confidence = float(adj_probs[pred_idx])

    top_indices = np.argsort(adj_probs)[::-1][:3]
    top_predictions = [[classes[i], float(adj_probs[i])] for i in top_indices]

    feedback = evaluate_sign_and_generate_feedback(
        predicted_sign=pred_sign,
        target_sign_candidate=target_sign,
        observations=observations
    )

    return {
        "predicted_sign": pred_sign,
        "confidence": confidence,
        "no_hands_detected": False,
        "top_predictions": top_predictions,
        "observations": observations,
        "feedback": feedback
    }

SIGN_DICTIONARY = {
    'hello': 'HELLO', 'hi': 'HELLO', 'thank you': 'THANK YOU', 'thanks': 'THANK YOU',
    'please': 'PLEASE', 'sorry': 'SORRY', 'yes': 'YES', 'no': 'NO', 'help': 'HELP',
    'what': 'WHAT', 'where': 'WHERE', 'who': 'WHO', 'why': 'WHY', 'how': 'HOW',
    'want': 'WANT', 'need': 'NEED', 'like': 'LIKE', 'eat': 'EAT', 'drink': 'DRINK',
    'water': 'WATER', 'go': 'GO', 'finish': 'FINISH', 'done': 'FINISH', 'mother': 'MOTHER',
    'mom': 'MOTHER', 'family': 'FAMILY', 'doctor': 'DOCTOR', 'school': 'SCHOOL', 'work': 'WORK'
}

MOTIONS_PATH = HERE / "sign_motions.json"
motions_cache = None

@app.get("/api/motions")
def get_all_motions():
    global motions_cache
    if motions_cache is None:
        if MOTIONS_PATH.exists():
            with open(MOTIONS_PATH, "r", encoding="utf-8") as f:
                motions_cache = json.load(f)
        else:
            motions_cache = {}
    return motions_cache

@app.get("/api/motions/{sign}")
def get_motion_for_sign(sign: str):
    global motions_cache
    if motions_cache is None:
        get_all_motions()
    sign_upper = sign.upper()
    if motions_cache and sign_upper in motions_cache:
        return {"sign": sign_upper, "frames": motions_cache[sign_upper]}
    return {"sign": sign_upper, "frames": []}

# ---------------------------------------------------------------------------
# Teacher Mode: "how to sign it" guide + reference clips from the ASL Citizen
# subset already on disk. Read-only: never modifies the dataset or the model.
# ---------------------------------------------------------------------------
import csv
from fastapi import HTTPException
from fastapi.responses import FileResponse

VIDEOS_DIR = PARENT / "videos"
SELECTION_CSV = PARENT / "selected_asl_citizen_25.csv"
# (selection csv, its video folder): original 25 signs + the 75 added for the 100-sign model
CLIP_SOURCES = [
    (SELECTION_CSV, VIDEOS_DIR),
    (PARENT / "expansion_100" / "selected_asl_citizen_new75.csv", PARENT / "expansion_100" / "videos"),
    # DO and 8 pronouns, added for the 109-sign model (expansion_more/)
    (PARENT / "expansion_more" / "selected_asl_citizen_new9.csv", PARENT / "expansion_more" / "videos"),
]
_reference_clips = None

_LOCATION_TEXT = {
    "temple": "Beside your forehead / temple",
    "chin": "At your chin",
    "mouth": "At your mouth",
    "chest_torso": "In front of your chest",
    "wrist": "At your other wrist",
}
_HANDSHAPE_TEXT = {
    "open_flat": "Flat hand, fingers together",
    "open_5": "Open hand, fingers spread (5-hand)",
    "fist": "Closed fist (S-hand)",
    "fist_thumb_up": "Fist with thumb up (A-hand)",
    "w_shape": "W-hand: index, middle and ring fingers up",
    "l_shape": "L-hand: thumb and index finger out",
    "y_shape": "Y-hand: thumb and pinky out",
    "f_shape": "F-hand: thumb and index touch, other fingers up",
    "c_shape": "C-hand, like holding a cup",
    "o_flat": "Flat O: fingertips pressed to the thumb",
    "claw": "Claw: fingers spread and bent",
    "bent_hand": "Bent hand: fingers bent at the knuckles",
    "bent_d": "Bent D-hand: index finger up and bent",
    "index_point": "Index finger pointing",
    "x_hook": "X-hand: index finger hooked",
    "snap_3": "Index and middle finger out, thumb ready to meet them",
    "middle_thumb_pinch": "Middle finger and thumb pinched",
}
_MOVEMENT_TEXT = {
    "wave": "Wave the hand (see the clip for the direction)",
    "tap": "Tap twice",
    "touch_drop": "Touch, then move down and away",
    "upward": "Lift upward",
    "nodding": "Nod the wrist up and down",
    "circular": "Small circles",
    "circle": "Small circles",
    "side_to_side": "Shake side to side",
    "wiggle": "Wiggle the fingers",
    "arc_forward": "Arc forward",
    "forward": "Move forward",
    "roll_forward": "Roll forward",
    "pull_inward": "Pull in toward your body",
    "pull_outward": "Pull out, away from your body",
    "open_flip": "Flip the hands outward",
    "clap": "Clap twice",
    "hook_down": "Bend the finger down",
    "tilt": "Tilt toward your mouth",
}


def _load_reference_clips():
    """sign -> ordered list of clip filenames. Seed (reference) signer first,
    then training-split clips from different participants, then the rest."""
    global _reference_clips
    if _reference_clips is not None:
        return _reference_clips
    clips = {}
    for csv_path, folder in CLIP_SOURCES:
        if not csv_path.exists():
            continue
        with open(csv_path, "r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                name = (row.get("video_file") or "").strip()
                sign = (row.get("sign") or "").strip().upper()
                if not name or not sign or not (folder / name).is_file():
                    continue
                row["_folder"] = folder
                clips.setdefault(sign, []).append(row)

    def rank(row):
        is_seed = "seed" in row["video_file"].lower()
        split_rank = {"train": 0, "val": 1, "test": 2}.get(row.get("split", ""), 3)
        return (0 if is_seed else 1, split_rank)

    ordered = {}
    for sign, rows in clips.items():
        rows.sort(key=rank)
        seen, first_pass, rest = set(), [], []
        for r in rows:  # one clip per participant first, so "another signer" really changes signer
            (rest if r.get("participant") in seen else first_pass).append(r)
            seen.add(r.get("participant"))
        ordered[sign] = [(r["_folder"], r["video_file"]) for r in first_pass + rest]
    _reference_clips = ordered
    return _reference_clips


@app.get("/api/sign_guide/{sign}")
def get_sign_guide(sign: str):
    sign_upper = sign.strip().upper()
    rules = ASL_SIGN_RULES.get(sign_upper)
    if rules is None:
        # Signs added for the 100-sign model have no hand-written rules: serve the real
        # example clips only, never invented descriptions.
        if sign_upper not in classes and sign_upper not in _load_reference_clips():
            raise HTTPException(status_code=404, detail=f"Unknown sign: {sign_upper}")
        return {
            "sign": sign_upper,
            "hands": None, "where": None, "handshape": None, "movement": None,
            "description": "", "tips": [],
            "reference_clips": len(_load_reference_clips().get(sign_upper, [])),
            "reliability": _sign_reliability().get(sign_upper),
        }
    shape_key = rules.get("primary_shape", "")
    handshape = _HANDSHAPE_TEXT.get(shape_key, shape_key.replace("_", " "))
    if rules.get("base_shape"):
        handshape += "; other hand flat, palm up"
    return {
        "sign": sign_upper,
        "hands": rules.get("hands", 1),
        "where": _LOCATION_TEXT.get(rules.get("location", ""), rules.get("location", "").replace("_", " ")),
        "handshape": handshape,
        "movement": _MOVEMENT_TEXT.get(rules.get("motion", ""), rules.get("motion", "").replace("_", " ")),
        "description": rules.get("description", ""),
        "tips": [msg for (_k, _v, msg) in rules.get("check_rules", [])],
        "reference_clips": len(_load_reference_clips().get(sign_upper, [])),
        "reliability": _sign_reliability().get(sign_upper),
    }


@app.get("/api/reference_video/{sign}")
def get_reference_video(sign: str, index: int = 0):
    clips = _load_reference_clips().get(sign.strip().upper(), [])
    if not clips:
        raise HTTPException(status_code=404, detail="No reference clip for this sign")
    folder, name = clips[index % len(clips)]
    path = (folder / name).resolve()
    if path.parent != folder.resolve() or not path.is_file():
        raise HTTPException(status_code=404, detail="Clip not found")
    return FileResponse(path, media_type="video/mp4", headers={"Cache-Control": "public, max-age=3600"})


@app.post("/api/translate")
def translate_text(payload: dict):
    text = payload.get("text", "")
    words = text.lower().replace("?", "").replace("!", "").replace(".", "").replace(",", "").split()
    glosses = []
    i = 0
    while i < len(words):
        if i + 1 < len(words):
            bigram = f"{words[i]} {words[i+1]}"
            if bigram in SIGN_DICTIONARY:
                glosses.append({"word": bigram, "gloss": SIGN_DICTIONARY[bigram], "supported": True})
                i += 2
                continue
        w = words[i]
        if w in SIGN_DICTIONARY:
            glosses.append({"word": w, "gloss": SIGN_DICTIONARY[w], "supported": True})
        else:
            glosses.append({"word": w, "gloss": None, "supported": False})
        i += 1
    return {"text": text, "glosses": glosses}

if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8001))
    uvicorn.run(app, host="0.0.0.0", port=port)
