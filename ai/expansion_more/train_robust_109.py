"""
train_robust_109.py - Same training as expansion_100/train_robust.py, on 109 signs (models_robust_109/).

Same data and the same official signer-independent splits as models_100:
  expansion_more/dataset_landmarks_109.npz  (100 signs + DO and 8 pronouns)
Differences from train_gru.py:
  * inputs are robust_features.to_robust_features (movement, hand shape relative to the hand,
    location relative to face/shoulders, dominant-hand canonicalisation)
  * every epoch each training clip gets fresh random variation (augment_raw): tilt, distance,
    hand angle, finger looseness, speed / frame-rate, missed second hand, mirror
  * bidirectional GRU with attention pooling, label smoothing, AdamW + cosine schedule
Model selection uses the CLEAN validation split only; the test split is evaluated once at
the end. Writes models_robust_109/ (models/, models_100/ and models_robust/ are not touched).

Usage (from C:\\asl_citizen_download):  .\\venv\\Scripts\\python.exe expansion_more\\train_robust_109.py
"""
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "expansion_100"))
from robust_features import RobustSignNet, augment_raw, to_robust_features  # noqa: E402

OUT = ROOT / "models_robust_109"
SEED = 42
EPOCHS = 160
PATIENCE = 35
BATCH = 64
HP = {"hidden": 160, "layers": 2, "dropout": 0.3}


def main():
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    torch.set_num_threads(6)
    OUT.mkdir(exist_ok=True)
    assert OUT.resolve() not in {(ROOT / n).resolve() for n in ("models", "models_100", "models_robust")}

    d = np.load(HERE / "dataset_landmarks_109.npz")
    X, y, split, classes = d["X"].astype(np.float32), d["y"].astype(np.int64), d["split"], list(d["classes"])
    tr, va, te = split == "train", split == "val", split == "test"
    Xtr, ytr = X[tr], y[tr]
    Fva, yva = torch.from_numpy(to_robust_features(X[va])), torch.from_numpy(y[va])
    Fte, yte = torch.from_numpy(to_robust_features(X[te])), y[te]
    print(f"train={len(Xtr)} val={len(yva)} test={len(yte)} classes={len(classes)}", flush=True)

    model = RobustSignNet(num_classes=len(classes), **HP)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)

    json.dump({"classes": classes, "label_to_id": {c: i for i, c in enumerate(classes)}},
              open(OUT / "label_map.json", "w"), indent=2)

    best, best_epoch, since, log = 0.0, 0, 0, []
    for epoch in range(1, EPOCHS + 1):
        t0 = time.time()
        # fresh variation every epoch (original + varied copy of every clip)
        aug = np.stack([augment_raw(x, rng) for x in Xtr])
        Ftr = torch.from_numpy(to_robust_features(np.concatenate([Xtr, aug])))
        Ytr = torch.from_numpy(np.concatenate([ytr, ytr]))
        perm = torch.randperm(len(Ytr))
        model.train(); total = 0.0
        for k in range(0, len(perm), BATCH):
            b = perm[k:k + BATCH]
            opt.zero_grad()
            loss = loss_fn(model(Ftr[b]), Ytr[b])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); total += loss.item() * len(b)
        sched.step()
        model.eval()
        with torch.no_grad():
            val_acc = (model(Fva).argmax(1) == yva).float().mean().item()
        log.append([epoch, round(total / len(perm), 4), round(val_acc, 4)])
        print(f"epoch {epoch:3d}  loss {total/len(perm):.3f}  val {val_acc:.1%}  {time.time()-t0:.1f}s", flush=True)
        if val_acc > best:
            best, best_epoch, since = val_acc, epoch, 0
            torch.save({"arch": "robust_v1", "model_state": model.state_dict(), "hyperparams": HP,
                        "classes": classes, "epoch": epoch, "val_acc": val_acc}, OUT / "best_model.pt")
        else:
            since += 1
            if since >= PATIENCE:
                print(f"early stop: no val improvement for {PATIENCE} epochs", flush=True)
                break

    with open(OUT / "training_log.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["epoch", "train_loss", "val_acc"]); w.writerows(log)

    # ---- final, single evaluation on the unseen TEST signers ----
    ck = torch.load(OUT / "best_model.pt", map_location="cpu")
    model.load_state_dict(ck["model_state"]); model.eval()
    with torch.no_grad():
        P = torch.softmax(model(Fte), 1).numpy()
    pred = P.argmax(1)
    top3 = np.mean([yte[i] in np.argsort(-P[i])[:3] for i in range(len(yte))])
    acc, prec = accuracy_score(yte, pred), precision_score(yte, pred, average="macro", zero_division=0)
    rec, f1 = recall_score(yte, pred, average="macro", zero_division=0), f1_score(yte, pred, average="macro", zero_division=0)
    cm = confusion_matrix(yte, pred, labels=list(range(len(classes))))
    lines = ["SignBridge AI - Robust 109-sign model test report", "=" * 50,
             "Dataset   : ASL Citizen (Desai et al., 2023, arXiv:2304.05934)",
             f"Signs     : {len(classes)}", f"Test split: {len(yte)} videos (signer-independent)",
             f"Best epoch: {ck['epoch']} (val_acc={ck['val_acc']:.1%})", "",
             f"  Accuracy  : {acc:.4f}  ({acc:.1%})", f"  Top-3     : {top3:.4f}  ({top3:.1%})",
             f"  Precision : {prec:.4f}  (macro)", f"  Recall    : {rec:.4f}  (macro)",
             f"  F1-score  : {f1:.4f}  (macro)", "", "Per-class accuracy", "-" * 30]
    for i, c in enumerate(classes):
        m = yte == i
        lines.append(f"  {c:<14} {(pred[m] == i).mean():>6.1%}  ({m.sum()} samples)")
    lines += ["", "Notes", "-" * 30,
              "  - Test split used once, after model selection on the validation split.",
              "  - Training variation: tilt, distance, hand angle, finger jitter, speed/frame rate,",
              "    missed second hand, mirror. Features: robust_features.py."]
    (OUT / "test_report.txt").write_text("\n".join(lines), encoding="utf-8")
    with open(OUT / "confusion_matrix.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow([""] + classes)
        for i, row in enumerate(cm):
            w.writerow([classes[i]] + row.tolist())
    print(f"\nTEST accuracy {acc:.1%}  top-3 {top3:.1%}  macro F1 {f1:.3f}  (best epoch {ck['epoch']}, val {ck['val_acc']:.1%})")


if __name__ == "__main__":
    main()
