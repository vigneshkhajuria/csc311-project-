"""CSC311 prediction script: random forest, NumPy/pandas only.

    from pred import predict_all
    predictions = predict_all("example_test_set.csv")   # -> list of "Baseball"/"Basketball"/"Soccer"

Files needed next to this script (created by random_forest/train.py):
    preprocessing.py                  shared survey encoder (stdlib + numpy + pandas only)
    artifacts/rf_preprocessing.npz    encoder fitted on the training rows
    artifacts/rf_model.npz            flattened forest

rf_model.npz layout: all trees concatenated into one node table with global indices.
    children_left/right[i]  global index of child node, -1 for a leaf
    feature[i], threshold[i]  split rule: go left if x[feature] <= threshold
    value[i, :]             class probabilities at node i (used at leaves)
    roots[t]                index of tree t's root
Prediction = mean over trees of the leaf probabilities, then argmax (same as sklearn).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
for folder in (HERE, HERE.parent):  # preprocessing.py next to this file, or at the repo root
    if (folder / "preprocessing.py").exists():
        sys.path.insert(0, str(folder))
        break
from preprocessing import SurveyPreprocessor  # noqa: E402

ARTIFACTS = HERE / "artifacts"


class RandomForestNumpy:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as data:
            self.left = data["children_left"].astype(np.int64)
            self.right = data["children_right"].astype(np.int64)
            self.feature = data["feature"].astype(np.int64)
            self.threshold = data["threshold"]
            self.value = data["value"]
            self.roots = data["roots"].astype(np.int64)
            self.classes = [str(c) for c in data["classes"]]
            self.n_features = int(data["n_features"])

    def predict_proba(self, X):
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or X.shape[1] != self.n_features:
            raise ValueError(f"Expected {self.n_features} features, got {X.shape}")
        # sklearn compares float32 inputs against float64 thresholds; do the same for exact parity.
        X = X.astype(np.float32).astype(np.float64)
        n = len(X)
        node = np.tile(self.roots, (n, 1))  # (rows, trees) current node per tree
        active = self.left[node] != -1
        while active.any():
            r, t = np.nonzero(active)
            current = node[r, t]
            go_left = X[r, self.feature[current]] <= self.threshold[current]
            node[r, t] = np.where(go_left, self.left[current], self.right[current])
            active[r, t] = self.left[node[r, t]] != -1
        return self.value[node].mean(axis=1)  # (rows, classes)

    def predict(self, X):
        return [self.classes[i] for i in self.predict_proba(X).argmax(axis=1)]


def load_encoder(path):
    return SurveyPreprocessor.load(path)


def predict_all(filename):
    """Read the CSV and return one predicted sport per row, in input order."""
    data = pd.read_csv(filename, keep_default_na=False, dtype=str)
    if len(data) == 0:
        return []
    encoder = load_encoder(ARTIFACTS / "rf_preprocessing.npz")
    model = RandomForestNumpy(ARTIFACTS / "rf_model.npz")
    return model.predict(encoder.transform(data))


if __name__ == "__main__":
    for label in predict_all(sys.argv[1]):
        print(label)
