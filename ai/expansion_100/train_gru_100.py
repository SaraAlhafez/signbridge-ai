"""
train_gru_100.py - Step 5 of the 100-sign expansion.

Runs the ORIGINAL train_gru.py training code unchanged (same model, augmentation,
hyperparameters, early stopping, single final test evaluation), but points every
input/output path at the expansion folders:

    input : expansion_100/dataset_landmarks_100.npz
    output: models_100/  (best_model.pt, label_map.json, training_log.csv,
                          test_report.txt, confusion_matrix.csv)

The original models/ folder (25-sign model) is never written.

Usage (from C:\\asl_citizen_download):
    .\\venv\\Scripts\\python.exe expansion_100\\train_gru_100.py
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

import train_gru as T   # original module; its main() reads these module-level paths

OUT = ROOT / "models_100"
OUT.mkdir(exist_ok=True)
T.DATA_PATH = HERE / "dataset_landmarks_100.npz"
T.MODELS_DIR = OUT
T.BEST_MODEL_PATH = OUT / "best_model.pt"
T.LABEL_MAP_PATH = OUT / "label_map.json"
T.LOG_PATH = OUT / "training_log.csv"
T.REPORT_PATH = OUT / "test_report.txt"
T.CONFMAT_PATH = OUT / "confusion_matrix.csv"

ORIGINAL = (ROOT / "models" / "best_model.pt").resolve()
for p in (T.BEST_MODEL_PATH, T.LABEL_MAP_PATH, T.REPORT_PATH, T.CONFMAT_PATH):
    assert p.resolve().parent != ORIGINAL.parent, "refusing to write into models/"

if __name__ == "__main__":
    T.main()
