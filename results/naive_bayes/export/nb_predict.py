"""Numpy/pandas-only Naive Bayes inference on the shared preprocessing artifact (drop-in for pred.py).

Files needed next to pred.py:  preprocessing.py, survey_params.npz, nb_params.npz
"""
import os
import numpy as np
import pandas as pd
from preprocessing import SurveyPreprocessor

_HERE = os.path.dirname(os.path.abspath(__file__))
_ENC = _NB = None


def _softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def predict_proba(df):
    global _ENC, _NB
    if _ENC is None:
        _ENC = SurveyPreprocessor.load(os.path.join(_HERE, "survey_params.npz"))
        z = np.load(os.path.join(_HERE, "nb_params.npz"), allow_pickle=False)
        _NB = {k: z[k] for k in z.files}
    A, kind = _NB, str(_NB["kind"])
    X = _ENC.transform(df)
    if kind in ("multinomial", "complement"):
        jll = X @ A["flp"].T + (A["prior"] if kind == "multinomial" else 0.0)
    elif kind == "bernoulli":
        Xb = (X > 0.0).astype(float)
        neg = np.log1p(-np.exp(A["flp"]))
        jll = Xb @ (A["flp"] - neg).T + neg.sum(axis=1) + A["prior"]
    else:  # gaussian
        jll = np.stack([A["prior"][c] - 0.5 * np.sum(np.log(2 * np.pi * A["var"][c]) + (X - A["theta"][c]) ** 2 / A["var"][c], axis=1)
                        for c in range(len(A["classes"]))], axis=1)
    return _softmax(jll)


def predict_all(filename):
    df = pd.read_csv(filename, keep_default_na=False, dtype=str)
    P = predict_proba(df)
    return [str(c) for c in _NB["classes"][P.argmax(axis=1)]]
