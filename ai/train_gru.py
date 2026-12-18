"""
train_gru.py – Train, validate, and evaluate a 2-layer GRU sign-language classifier.

Architecture
------------
Input  : (batch, 32, 225)   – 32 time-steps × 225 landmark features
GRU 1  : 256 hidden units, dropout 0.4
GRU 2  : 128 hidden units, dropout 0.4
FC     : 128 → 25  (one output per sign class)
Output : softmax probabilities over 25 signs

Training details
----------------
- Loss       : CrossEntropyLoss (standard for multi-class)
- Optimizer  : Adam, lr=1e-3, weight_decay=1e-4
- Scheduler  : ReduceLROnPlateau (patience=5, factor=0.5)
- Epochs     : up to 80, with early stopping (patience=15)
- Batch size : 32 (small because dataset is small)
- Augmentation: 4× on training set only (see augment.py)

Honest evaluation
-----------------
The test split is used ONCE at the very end.
During training we only look at train loss and val accuracy.
Reported metrics: accuracy, macro precision, recall, F1, confusion matrix.

Output files (saved to models/)
--------------------------------
  best_model.pt       – best checkpoint (by val accuracy)
  label_map.json      – {"HELLO": 0, "THANK YOU": 1, ...}
  training_log.csv    – epoch-by-epoch train loss and val accuracy
  test_report.txt     – final test-split metrics (written once)
  confusion_matrix.csv – confusion matrix rows/cols = sign names
"""

import json
import csv
import sys
import io
import time
from pathlib import Path

# Ensure standard output handles UTF-8 on Windows
if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
)

from augment import augment_training_set

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
DATA_PATH = HERE / "dataset_landmarks.npz"
MODELS_DIR = HERE / "models"
MODELS_DIR.mkdir(exist_ok=True)

BEST_MODEL_PATH  = MODELS_DIR / "best_model.pt"
LABEL_MAP_PATH   = MODELS_DIR / "label_map.json"
LOG_PATH         = MODELS_DIR / "training_log.csv"
REPORT_PATH      = MODELS_DIR / "test_report.txt"
CONFMAT_PATH     = MODELS_DIR / "confusion_matrix.csv"

# ---------------------------------------------------------------------------
# Hyperparameters
# ---------------------------------------------------------------------------
HIDDEN1       = 256
HIDDEN2       = 128
DROPOUT       = 0.4
LR            = 1e-3
WEIGHT_DECAY  = 1e-4
BATCH_SIZE    = 32
MAX_EPOCHS    = 80
EARLY_STOP    = 15     # stop if val accuracy does not improve for this many epochs
LR_PATIENCE   = 5
LR_FACTOR     = 0.5
SEED          = 42


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
class SignGRU(nn.Module):
    """
    Two-layer GRU followed by a fully-connected classifier.

    Why GRU instead of LSTM?
      GRU has fewer parameters (good for small datasets) and trains faster,
      while performing similarly to LSTM on sequence tasks of this length.
    """

    def __init__(self, input_size=225, hidden1=HIDDEN1, hidden2=HIDDEN2,
                 num_classes=25, dropout=DROPOUT):
        super().__init__()
        self.gru1 = nn.GRU(input_size, hidden1, batch_first=True)
        self.dropout1 = nn.Dropout(dropout)
        self.gru2 = nn.GRU(hidden1, hidden2, batch_first=True)
        self.dropout2 = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden2, num_classes)

    def forward(self, x):
        # x: (batch, seq_len=32, features=225)
        out, _ = self.gru1(x)                  # (batch, 32, hidden1)
        out = self.dropout1(out)
        out, _ = self.gru2(out)                 # (batch, 32, hidden2)
        out = self.dropout2(out)
        out = out[:, -1, :]                     # take the last time-step
        return self.fc(out)                     # (batch, num_classes)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)


def load_data():
    """Load the npz file and return split arrays."""
    print(f"Loading {DATA_PATH.name} ...", end=" ", flush=True)
    d = np.load(DATA_PATH, allow_pickle=True)
    X       = d["X"].astype(np.float32)      # (782, 32, 225)
    y       = d["y"].astype(np.int64)        # (782,)
    split   = d["split"]                     # (782,) with 'train'/'val'/'test'
    classes = d["classes"].tolist()          # ['DOCTOR', 'DRINK', ...]
    print(f"OK – {len(X)} videos, {len(classes)} classes")
    return X, y, split, classes


def make_tensors(X, y):
    return torch.from_numpy(X), torch.from_numpy(y)


def evaluate(model, loader, device):
    """Return loss and accuracy on a DataLoader. Model put into eval mode."""
    model.eval()
    criterion = nn.CrossEntropyLoss()
    total_loss, correct, total = 0.0, 0, 0
    all_preds, all_labels = [], []
    with torch.no_grad():
        for Xb, yb in loader:
            Xb, yb = Xb.to(device), yb.to(device)
            logits = model(Xb)
            loss = criterion(logits, yb)
            total_loss += loss.item() * len(yb)
            preds = logits.argmax(dim=1)
            correct += (preds == yb).sum().item()
            total += len(yb)
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(yb.cpu().tolist())
    return total_loss / total, correct / total, all_preds, all_labels


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------
def main():
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ---- Load data ----
    X, y, split, classes = load_data()
    num_classes = len(classes)

    mask_tr  = split == "train"
    mask_val = split == "val"
    mask_te  = split == "test"

    X_train, y_train = X[mask_tr], y[mask_tr]
    X_val,   y_val   = X[mask_val], y[mask_val]
    X_test,  y_test  = X[mask_te],  y[mask_te]

    print(f"  train={len(X_train)}  val={len(X_val)}  test={len(X_test)}")

    # ---- Augmentation (training only) ----
    print("Augmenting training set (4×) ...", end=" ", flush=True)
    X_train_aug, y_train_aug = augment_training_set(X_train, y_train, seed=SEED)
    print(f"train {len(X_train)} → {len(X_train_aug)} samples")

    # ---- DataLoaders ----
    Xt, yt = make_tensors(X_train_aug, y_train_aug)
    Xv, yv = make_tensors(X_val, y_val)
    Xte, yte = make_tensors(X_test, y_test)

    train_loader = DataLoader(TensorDataset(Xt, yt),   batch_size=BATCH_SIZE, shuffle=True,  drop_last=False)
    val_loader   = DataLoader(TensorDataset(Xv, yv),   batch_size=BATCH_SIZE, shuffle=False)
    test_loader  = DataLoader(TensorDataset(Xte, yte), batch_size=BATCH_SIZE, shuffle=False)

    # ---- Model ----
    model = SignGRU(input_size=225, hidden1=HIDDEN1, hidden2=HIDDEN2,
                    num_classes=num_classes, dropout=DROPOUT).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_params:,}")

    criterion  = nn.CrossEntropyLoss()
    optimizer  = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler  = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", patience=LR_PATIENCE, factor=LR_FACTOR, verbose=True
    )

    # ---- Save label map ----
    label_map = {cls: i for i, cls in enumerate(classes)}
    with open(LABEL_MAP_PATH, "w") as f:
        json.dump({"classes": classes, "label_to_id": label_map}, f, indent=2)
    print(f"Label map saved → {LABEL_MAP_PATH.name}")

    # ---- Training ----
    best_val_acc    = 0.0
    epochs_no_improve = 0
    log_rows        = []

    print(f"\n{'Epoch':>5}  {'Train Loss':>10}  {'Val Loss':>8}  {'Val Acc':>8}  {'LR':>10}  {'Time':>6}")
    print("-" * 60)

    for epoch in range(1, MAX_EPOCHS + 1):
        t0 = time.time()
        model.train()
        train_loss = 0.0
        for Xb, yb in train_loader:
            Xb, yb = Xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(Xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss += loss.item() * len(yb)
        train_loss /= len(Xt)

        val_loss, val_acc, _, _ = evaluate(model, val_loader, device)
        scheduler.step(val_acc)
        elapsed = time.time() - t0
        current_lr = optimizer.param_groups[0]["lr"]

        print(f"{epoch:>5}  {train_loss:>10.4f}  {val_loss:>8.4f}  {val_acc:>7.1%}  {current_lr:>10.2e}  {elapsed:>5.1f}s")
        log_rows.append([epoch, round(train_loss, 5), round(val_loss, 5), round(val_acc, 5), current_lr])

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                "epoch": epoch,
                "model_state": model.state_dict(),
                "val_acc": val_acc,
                "classes": classes,
                "hyperparams": {
                    "hidden1": HIDDEN1, "hidden2": HIDDEN2,
                    "dropout": DROPOUT, "input_size": 225, "seq_len": 32
                }
            }, BEST_MODEL_PATH)
            epochs_no_improve = 0
            print(f"         ✓ Best val acc {val_acc:.1%} → saved model")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= EARLY_STOP:
                print(f"\nEarly stopping: val acc has not improved for {EARLY_STOP} epochs.")
                break

    # ---- Save training log ----
    with open(LOG_PATH, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "val_loss", "val_acc", "lr"])
        writer.writerows(log_rows)
    print(f"\nTraining log saved → {LOG_PATH.name}")

    # ---- Final evaluation on TEST set (run only once) ----
    print("\n" + "=" * 60)
    print("FINAL EVALUATION ON TEST SET (run once, honest numbers)")
    print("=" * 60)

    # Load best checkpoint
    ckpt = torch.load(BEST_MODEL_PATH, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    print(f"Best checkpoint: epoch {ckpt['epoch']}, val_acc={ckpt['val_acc']:.1%}")

    _, test_acc, preds, labels = evaluate(model, test_loader, device)

    acc  = accuracy_score(labels, preds)
    prec = precision_score(labels, preds, average="macro", zero_division=0)
    rec  = recall_score(labels, preds, average="macro", zero_division=0)
    f1   = f1_score(labels, preds, average="macro", zero_division=0)
    cm   = confusion_matrix(labels, preds, labels=list(range(num_classes)))

    print(f"\n  Accuracy  : {acc:.4f}  ({acc:.1%})")
    print(f"  Precision : {prec:.4f}  (macro)")
    print(f"  Recall    : {rec:.4f}  (macro)")
    print(f"  F1-score  : {f1:.4f}  (macro)")
    print(f"\n  Test samples: {len(labels)}  |  Classes: {num_classes}")

    # Per-class breakdown
    print("\n  Per-class accuracy:")
    for i, cls in enumerate(classes):
        cls_mask = [l == i for l in labels]
        cls_preds = [p for l, p in zip(labels, preds) if l == i]
        if cls_mask:
            cls_acc = sum(1 for cp in cls_preds if cp == i) / sum(cls_mask)
            count = sum(cls_mask)
            print(f"    {cls:<12} {cls_acc:>6.1%}  ({count} samples)")

    # ---- Write test_report.txt ----
    report_lines = [
        "SignBridge AI – GRU Model Test Report",
        "=" * 50,
        f"Dataset   : ASL Citizen (Desai et al., 2023, arXiv:2304.05934)",
        f"Signs     : {num_classes} ({', '.join(classes)})",
        f"Test split: {len(labels)} videos (signer-independent)",
        f"Best epoch: {ckpt['epoch']} (val_acc={ckpt['val_acc']:.1%})",
        "",
        "Overall Metrics",
        "-" * 30,
        f"  Accuracy  : {acc:.4f}  ({acc:.1%})",
        f"  Precision : {prec:.4f}  (macro)",
        f"  Recall    : {rec:.4f}  (macro)",
        f"  F1-score  : {f1:.4f}  (macro)",
        "",
        "Per-class Accuracy",
        "-" * 30,
    ]
    for i, cls in enumerate(classes):
        cls_mask = [l == i for l in labels]
        cls_preds = [p for l, p in zip(labels, preds) if l == i]
        if cls_mask:
            cls_acc = sum(1 for cp in cls_preds if cp == i) / sum(cls_mask)
            count = sum(cls_mask)
            report_lines.append(f"  {cls:<14} {cls_acc:>6.1%}  ({count} samples)")

    report_lines += [
        "",
        "Notes",
        "-" * 30,
        "  - These are REAL numbers from the held-out test split.",
        "  - Test split never seen during training or model selection.",
        "  - Each class has ~10-17 test samples (small dataset — take results with caution).",
        "  - Signer-independent splits: no participant appears in two splits.",
        "  - Augmentation (mirror, noise, time-warp) applied to training set only.",
        "  - Model: 2-layer GRU (256→128 hidden units), dropout=0.4.",
    ]

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines))
    print(f"\nTest report saved → {REPORT_PATH}")

    # ---- Save confusion matrix ----
    with open(CONFMAT_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([""] + classes)
        for i, row in enumerate(cm):
            writer.writerow([classes[i]] + row.tolist())
    print(f"Confusion matrix saved → {CONFMAT_PATH.name}")

    print("\nAll done. Check models/ folder for all output files.")


if __name__ == "__main__":
    main()
