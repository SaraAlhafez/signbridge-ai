"""
eval_continuous.py - Measure continuous (multi-sign) recognition honestly.

ASL Citizen has no sentence videos, so test "sentences" are built by joining the
full-length landmark sequences of 2-4 real clips (different signs) from ONE split.
Each clip keeps its own natural start/end rest, like a learner pausing between signs.

Metrics
  count_ok   : segmenter found exactly as many signs as were performed
  sign_error : Levenshtein(substitutions + deletions + insertions) / signs performed
  exact      : every sign right, nothing missing or extra, correct order
  isolated   : accuracy of the same model on the same clips one at a time (upper bound)

Usage (from C:\\asl_citizen_download):
  .\\venv\\Scripts\\python.exe expansion_100\\eval_continuous.py --model models --split val --tune
  .\\venv\\Scripts\\python.exe expansion_100\\eval_continuous.py --model models --split test
"""
import argparse
import csv
import itertools
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "backend"))
from landmark_utils import resample_sequence           # noqa: E402
from continuous import SegmenterConfig, recognise_sequence   # noqa: E402
from train_gru import SignGRU                          # noqa: E402

RAW = HERE / "landmarks_raw"


def load_model(model_dir):
    # any model type (original GRU or robust_v1) via model_zoo
    sys.path.insert(0, str(HERE))
    from model_zoo import load_any
    predict, classes = load_any(ROOT / model_dir)

    def classify(seq32):
        return predict(seq32[None].astype(np.float32))[0]
    return classify, list(classes)


def clips_for(split, classes):
    rows = []
    for csv_path in (ROOT / "selected_asl_citizen_25.csv", HERE / "selected_asl_citizen_new75.csv"):
        if csv_path.exists():
            rows += list(csv.DictReader(open(csv_path, encoding="utf-8", newline="")))
    out = []
    for r in rows:
        p = RAW / (r["video_file"] + ".npy")
        if r["split"] == split and r["sign"] in classes and p.exists():
            out.append((r["sign"], np.load(p)))
    return out


def levenshtein(a, b):
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, d[0] = d[0], i
        for j, y in enumerate(b, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (x != y))
    return d[len(b)]


def make_sentences(clips, n, seed):
    rng = random.Random(seed)
    sents = []
    for _ in range(n):
        k = rng.randint(2, 4)
        picked, used = [], set()
        while len(picked) < k:
            sign, seq = rng.choice(clips)
            if sign not in used:
                used.add(sign); picked.append((sign, seq))
        sents.append(picked)
    return sents


def evaluate(sents, classify, classes, cfg, min_conf):
    count_ok = exact = errors = total = 0
    for sent in sents:
        truth = [s for s, _ in sent]
        feats = np.concatenate([seq for _, seq in sent])
        pred = [r["sign"] or "?" for r in recognise_sequence(feats, classify, classes, cfg, min_conf)]
        count_ok += len(pred) == len(truth)
        exact += pred == truth
        errors += levenshtein(truth, pred); total += len(truth)
    n = len(sents)
    return {"count_ok": count_ok / n, "sign_error": errors / total, "exact": exact / n}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models")
    ap.add_argument("--split", default="val")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--tune", action="store_true")
    ap.add_argument("--rest_y", type=float, default=None)
    ap.add_argument("--gap", type=float, default=None)
    ap.add_argument("--context", type=float, default=None)
    args = ap.parse_args()

    classify, classes = load_model(args.model)
    clips = clips_for(args.split, classes)
    print(f"model={args.model} ({len(classes)} signs)  split={args.split}  clips={len(clips)}")
    iso = np.mean([classes[int(np.argmax(classify(resample_sequence(s, 32))))] == y for y, s in clips])
    print(f"isolated accuracy on these clips: {iso:.1%}")
    sents = make_sentences(clips, args.n, seed=7)
    print(f"sentences: {len(sents)} (2-4 signs, mean {np.mean([len(s) for s in sents]):.2f})")

    if args.tune:
        best = None
        for rest_y, gap, ctx in itertools.product((1.2, 1.4, 1.6, 2.0), (0.2, 0.27, 0.4), (0.3, 0.5, 0.8)):
            cfg = SegmenterConfig(rest_y=rest_y, min_gap_s=gap, context_s=ctx)
            r = evaluate(sents, classify, classes, cfg, 0.38)
            print(f"rest_y={rest_y} gap={gap} ctx={ctx}: count_ok={r['count_ok']:.1%} "
                  f"sign_error={r['sign_error']:.1%} exact={r['exact']:.1%}", flush=True)
            if best is None or r["sign_error"] < best[0]["sign_error"]:
                best = (r, rest_y, gap, ctx)
        print("BEST on", args.split, best)
    else:
        cfg = SegmenterConfig()
        if args.rest_y is not None: cfg.rest_y = args.rest_y
        if args.gap is not None: cfg.min_gap_s = args.gap
        if args.context is not None: cfg.context_s = args.context
        r = evaluate(sents, classify, classes, cfg, 0.38)
        print(f"settings rest_y={cfg.rest_y} gap={cfg.min_gap_s} ctx={cfg.context_s}")
        print(f"count_ok={r['count_ok']:.1%}  sign_error={r['sign_error']:.1%}  exact={r['exact']:.1%}")


if __name__ == "__main__":
    main()
