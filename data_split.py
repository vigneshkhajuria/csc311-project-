"""Shared respondent partition and development CV helpers."""
from pathlib import Path

import numpy as np
import pandas as pd

from preprocessing import FEATURE_COLUMNS

DATA_FILE = Path(__file__).resolve().parent / "data/csc311_project_training_202609.csv"
LABELS = ("Baseball", "Basketball", "Soccer")
SEED = 42
TEST_FRACTION = 0.2


def load_training_data(path=DATA_FILE):
    """Read raw strings and validate survey schema and respondent/label structure."""
    frame = pd.read_csv(path, keep_default_na=False, dtype=str)
    required = {"id", "label", *FEATURE_COLUMNS.values()}
    if set(frame.columns) != required:
        raise ValueError("Unexpected training CSV columns")
    counts = frame.groupby(["id", "label"], sort=False).size()
    if (frame.empty or frame["id"].str.strip().eq("").any()
            or set(frame["label"]) != set(LABELS)
            or len(counts) != frame["id"].nunique() * len(LABELS)
            or not counts.eq(1).all()):
        raise ValueError("Expected one row per sport for every respondent with a valid ID")
    return frame


def respondent_split(frame):
    """Return development and reserved integer row positions in original order."""
    ids = frame["id"]
    shuffled = np.random.default_rng(SEED).permutation(ids.unique())
    n_test = int(round(len(shuffled) * TEST_FRACTION))
    reserved = ids.isin(shuffled[:n_test]).to_numpy()
    dev, test = np.flatnonzero(~reserved), np.flatnonzero(reserved)
    assert set(ids.iloc[dev]).isdisjoint(ids.iloc[test])
    return dev, test


def development_data(path=DATA_FILE):
    """Read and validate the source, then return only development rows."""
    frame = load_training_data(path)
    dev, _ = respondent_split(frame)
    return frame.iloc[dev].reset_index(drop=True)


def separate_xy_groups(frame):
    """Return raw question DataFrame, string labels, and respondent groups."""
    return frame.loc[:, list(FEATURE_COLUMNS.values())], frame["label"].to_numpy(), frame["id"].to_numpy()


def grouped_cv(groups):
    """Yield deterministic (training positions, validation positions) for five folds."""
    from sklearn.model_selection import GroupKFold

    groups = np.asarray(groups)
    for train, val in GroupKFold(n_splits=5).split(np.zeros(len(groups)), groups=groups):
        assert set(groups[train]).isdisjoint(groups[val])
        yield train, val
