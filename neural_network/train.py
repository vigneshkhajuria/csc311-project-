"""Train and measure a fixed-budget MLP on the canonical development folds."""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from time import perf_counter
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import accuracy_score, f1_score, log_loss
from sklearn.neural_network import MLPClassifier
from threadpoolctl import threadpool_limits

from data_split import LABELS, development_data, grouped_cv, separate_xy_groups
from preprocessing import PreprocessingConfig, SurveyPreprocessor

RESULTS = Path(__file__).resolve().parent / "results"
PROFILES = {
    "default": PreprocessingConfig(),
    "compact": PreprocessingConfig(min_df=5, max_terms=75),
    "bigrams": PreprocessingConfig(word_ngrams=2),
    "tfidf": PreprocessingConfig(text_weight="tfidf"),
}
METRICS = ("accuracy", "macro_f1", "log_loss")


@dataclass(frozen=True)
class MLPConfig:
    hidden: tuple[int, ...] = (64,)
    alpha: float = 0.001
    learning_rate: float = 0.001
    epochs: int = 300
    profile: str = "default"

    @property
    def id(self):
        layers = "x".join(map(str, self.hidden))
        return f"h{layers}_a{self.alpha:g}_lr{self.learning_rate:g}_e{self.epochs}_{self.profile}"


BASELINE = MLPConfig()


def parameter_count(n_features, hidden, n_classes=len(LABELS)):
    widths = (n_features, *hidden, n_classes)
    return sum((inputs + 1) * outputs for inputs, outputs in zip(widths, widths[1:]))


def fit_mlp(X, y, config, seed=42):
    model = MLPClassifier(
        hidden_layer_sizes=config.hidden,
        activation="relu",
        solver="adam",
        learning_rate_init=config.learning_rate,
        batch_size=64,
        alpha=config.alpha,
        max_iter=config.epochs,
        random_state=seed,
        early_stopping=False,
        tol=0.0,
        n_iter_no_change=config.epochs,
    )
    start = perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(X, y)
    elapsed = perf_counter() - start
    notices = [str(w.message) for w in caught if issubclass(w.category, ConvergenceWarning)]
    for warning in caught:
        if not issubclass(warning.category, ConvergenceWarning):
            warnings.warn_explicit(warning.message, warning.category, warning.filename, warning.lineno)
    if tuple(model.classes_) != LABELS or model.out_activation_ != "softmax":
        raise ValueError("Expected the three canonical sports in probability column order")
    return model, elapsed, notices


def score(y, probabilities):
    prediction = np.asarray(LABELS)[probabilities.argmax(axis=1)]
    return {
        "accuracy": accuracy_score(y, prediction),
        "macro_f1": f1_score(y, prediction, average="macro", labels=LABELS, zero_division=0),
        "log_loss": log_loss(y, probabilities, labels=LABELS),
    }


class DevelopmentCV:
    """Cache one encoding per preprocessing profile and training fold."""

    def __init__(self):
        self.X, self.y, self.groups = separate_xy_groups(development_data())
        self.folds = list(grouped_cv(self.groups))
        self._encoded = {}

    def encoded_fold(self, profile, fold):
        key = profile, fold
        if key not in self._encoded:
            train, val = self.folds[fold]
            prep = SurveyPreprocessor(PROFILES[profile]).fit(self.X.iloc[train])
            self._encoded[key] = prep.transform(self.X.iloc[train]), prep.transform(self.X.iloc[val])
        return self._encoded[key]

    def run(self, config, seed=42, stage="evaluation"):
        rows, curves = [], []
        oof = np.full((len(self.y), len(LABELS)), np.nan)
        for fold, (train, val) in enumerate(self.folds):
            X_train, X_val = self.encoded_fold(config.profile, fold)
            model, elapsed, notices = fit_mlp(X_train, self.y[train], config, seed)
            val_probabilities = model.predict_proba(X_val)
            if np.isfinite(oof[val]).any():
                raise ValueError("Repeated validation observations")
            oof[val] = val_probabilities
            row = {
                "config_id": config.id, "stage": stage, "fold": fold + 1, "seed": seed,
                "architecture": json.dumps(config.hidden), "profile": config.profile,
                "alpha": config.alpha, "learning_rate": config.learning_rate,
                "batch_size": model.batch_size, "requested_epochs": config.epochs,
                "actual_epochs": model.n_iter_, "features": X_train.shape[1],
                "parameters": parameter_count(X_train.shape[1], config.hidden),
                "train_rows": len(train), "val_rows": len(val), "train_seconds": elapsed,
                "final_objective": model.loss_, "convergence_warnings": json.dumps(notices),
            }
            for prefix, truth, probs in (
                ("train", self.y[train], model.predict_proba(X_train)),
                ("val", self.y[val], val_probabilities),
            ):
                row.update({f"{prefix}_{key}": value for key, value in score(truth, probs).items()})
            rows.append(row)
            curves.append(model.loss_curve_)
        if not np.isfinite(oof).all():
            raise ValueError("Incomplete out-of-fold probabilities")
        return pd.DataFrame(rows), curves, oof


def summarize(rows):
    columns = [f"{part}_{metric}" for part in ("train", "val") for metric in METRICS]
    columns += ["features", "parameters", "actual_epochs", "train_seconds"]
    summary = rows.groupby(["config_id", "stage", "seed"], sort=False)[columns].agg(["mean", "std"])
    summary.columns = [f"{name}_{statistic}" for name, statistic in summary.columns]
    return summary.reset_index()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Optional destination for baseline fold CSV")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        rows, _, _ = DevelopmentCV().run(BASELINE, stage="architecture")
    if args.out:
        rows.to_csv(args.out, index=False)
    print(rows[["fold", "features", "parameters", "actual_epochs", "val_accuracy", "val_macro_f1"]].to_string(index=False))
    print(summarize(rows).filter(regex="^val_").to_string(index=False))


if __name__ == "__main__":
    main()
