"""Shared helpers for random-forest tuning on the canonical grouped development folds.

Every evaluation uses `data_split.development_data()` (seed-42, 80/20 respondent split, 696 rows),
`data_split.grouped_cv` (five-fold GroupKFold) and a fresh `SurveyPreprocessor` fitted on the
training rows of each fold only. Reserved rows are never touched in this module.
"""
from __future__ import annotations

import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, log_loss

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data_split import LABELS, development_data, grouped_cv, separate_xy_groups  # noqa: E402
from preprocessing import PreprocessingConfig, SurveyPreprocessor  # noqa: E402

RESULTS = Path(__file__).resolve().parent / "results"
RESULTS.mkdir(exist_ok=True)

# Fixed forest settings (not tuned): proposal specifies bootstrap sampling and Gini impurity.
FIXED = dict(criterion="gini", bootstrap=True, n_jobs=2)

# Preprocessing profiles compared in stage 2. "default" is the shared team default.
PROFILES = {
    "default": PreprocessingConfig(),
    "no_missing_flags": PreprocessingConfig(missing_indicators=False),
    "likert_onehot": PreprocessingConfig(likert="onehot"),
    "trim_checkboxes": PreprocessingConfig(min_option_fraction=0.05),
    "tfidf": PreprocessingConfig(text_weight="tfidf"),
    "counts": PreprocessingConfig(text_weight="count"),
    "bigrams": PreprocessingConfig(word_ngrams=2),
    "compact_vocab": PreprocessingConfig(min_df=5, max_terms=75),
    "colour_text": PreprocessingConfig(colour="text"),
    "raw_price": PreprocessingConfig(price="raw"),
}

_DATA = None
_CACHE: dict[str, list] = {}


def data():
    global _DATA
    if _DATA is None:
        X, y, groups = separate_xy_groups(development_data())
        _DATA = (X, y, groups, list(grouped_cv(groups)))
    return _DATA


def fold_matrices(profile: str, config: PreprocessingConfig | None = None):
    """Encoder fitted on each fold's training rows only; cached per profile (deterministic)."""
    if profile not in _CACHE:
        config = config or PROFILES[profile]
        X, y, _, folds = data()
        out = []
        for train, val in folds:
            prep = SurveyPreprocessor(config).fit(X.iloc[train])
            out.append((prep.transform(X.iloc[train]), y[train], prep.transform(X.iloc[val]), y[val]))
        _CACHE[profile] = out
    return _CACHE[profile]


def node_count(model):
    return int(sum(tree.tree_.node_count for tree in model.estimators_))


def evaluate(params: dict, profile: str = "default", seed: int = 42, stage: str = "", oof=False):
    """Fit one forest per fold; return per-fold metric rows (and optionally OOF probabilities)."""
    rows, oof_proba = [], None
    X, y, _, folds = data()
    if oof:
        oof_proba = np.zeros((len(y), len(LABELS)))
    for fold, ((Xtr, ytr, Xva, yva), (_, val_idx)) in enumerate(zip(fold_matrices(profile), folds), 1):
        start = time.perf_counter()
        model = RandomForestClassifier(random_state=seed, **FIXED, **params).fit(Xtr, ytr)
        fit_s = time.perf_counter() - start
        assert tuple(model.classes_) == LABELS
        ptr, pva = model.predict_proba(Xtr), model.predict_proba(Xva)
        htr, hva = model.classes_[ptr.argmax(1)], model.classes_[pva.argmax(1)]
        if oof:
            oof_proba[val_idx] = pva
        rows.append(dict(
            stage=stage, profile=profile, seed=seed, fold=fold,
            config=config_id(params), params=json.dumps(params, sort_keys=True),
            n_train=len(ytr), n_val=len(yva), n_features=Xtr.shape[1],
            train_acc=accuracy_score(ytr, htr), train_f1=f1_score(ytr, htr, average="macro"),
            train_logloss=log_loss(ytr, ptr, labels=list(LABELS)),
            val_acc=accuracy_score(yva, hva), val_f1=f1_score(yva, hva, average="macro"),
            val_logloss=log_loss(yva, pva, labels=list(LABELS)),
            nodes=node_count(model), fit_seconds=fit_s,
        ))
    return (rows, oof_proba) if oof else rows


def config_id(params: dict) -> str:
    p = params
    return (f"t{p['n_estimators']}_d{p['max_depth']}_l{p['min_samples_leaf']}"
            f"_f{p['max_features']}")


def summarize(frame: pd.DataFrame, keys=("stage", "profile", "seed", "config")) -> pd.DataFrame:
    metrics = ["train_acc", "train_f1", "train_logloss", "val_acc", "val_f1", "val_logloss",
               "nodes", "n_features", "fit_seconds"]
    g = frame.groupby(list(keys), sort=False)
    out = g[metrics].agg(["mean", "std"])  # pandas std = sample SD (ddof=1)
    out.columns = [f"{m}_{s}" for m, s in out.columns]
    out["params"] = g["params"].first()
    return out.reset_index()


def select(summary: pd.DataFrame, margin: float = 0.003) -> pd.DataFrame:
    """Selection rule: max mean val macro-F1; within `margin` of the max, prefer fewer mean
    nodes (smaller/simpler forest), then lower F1 SD, then higher accuracy, then config id."""
    best = summary["val_f1_mean"].max()
    near = summary[summary["val_f1_mean"] >= best - margin].copy()
    near = near.sort_values(["nodes_mean", "val_f1_std", "val_acc_mean", "config"],
                            ascending=[True, True, False, True])
    return near


def append_results(rows, name="cv_results.csv"):
    path = RESULTS / name
    frame = pd.DataFrame(rows)
    frame.to_csv(path, mode="a", header=not path.exists(), index=False)
    return frame


def profile_dict(profile):
    return asdict(PROFILES[profile])
