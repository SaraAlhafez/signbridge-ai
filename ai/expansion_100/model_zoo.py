"""
model_zoo.py - Load any trained SignBridge model folder and get a batch predictor.

Works for the original GRU checkpoints (models/, models_100/) and for the robust model
(models_robust/), whose checkpoint records "arch": "robust_v1" and uses
robust_features.py to turn the raw 225 landmark features into its own inputs.
predict(X) takes raw (N, 32, 225) landmark sequences and returns (N, classes) probabilities.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(HERE))


def load_any(model_dir):
    model_dir = Path(model_dir)
    ck = torch.load(model_dir / "best_model.pt", map_location="cpu")
    classes = json.load(open(model_dir / "label_map.json"))["classes"]
    arch = ck.get("arch", "gru_v1")
    if arch == "robust_v1":
        from robust_features import RobustSignNet, to_robust_features
        hp = ck["hyperparams"]
        m = RobustSignNet(num_classes=len(classes), **hp)
        m.load_state_dict(ck["model_state"]); m.eval()

        def predict(X):
            with torch.no_grad():
                F = torch.from_numpy(to_robust_features(np.asarray(X, np.float32)))
                return torch.softmax(m(F), 1).numpy()
        return predict, classes

    from train_gru import SignGRU
    hp = ck.get("hyperparams", {})
    m = SignGRU(hp.get("input_size", 225), hp.get("hidden1", 256), hp.get("hidden2", 128),
                len(classes), hp.get("dropout", 0.4))
    m.load_state_dict(ck["model_state"]); m.eval()

    def predict(X):
        with torch.no_grad():
            return torch.softmax(m(torch.from_numpy(np.asarray(X, np.float32))), 1).numpy()
    return predict, classes
