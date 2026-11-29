"""Compare preprocessing with fixed reference estimators on development folds."""
from dataclasses import asdict, replace
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from threadpoolctl import threadpool_limits

from data_split import development_data, grouped_cv, separate_xy_groups
from preprocessing import PreprocessingConfig, SurveyPreprocessor

BASE = PreprocessingConfig()
VARIANTS = {
    "baseline": {},
    "likert_onehot": {"likert": "onehot"},
    "counts": {"text_weight": "count"},
    "tfidf": {"text_weight": "tfidf"},
    "bigrams": {"word_ngrams": 2},
    "song_chars": {"song_chars": True},
    "smaller_vocab": {"min_df": 5, "max_terms": 75},
    "colour_text": {"colour": "text"},
    "raw_price": {"price": "raw"},
    "clipped_price": {"price": "clip"},
    "no_missing_flags": {"missing_indicators": False},
    "no_numeric_scaling": {"scale_numeric": False},
    "trim_checkboxes": {"min_option_fraction": .05},
}
MODELS = {
    "logistic": (LogisticRegression, {"C": 1.0, "solver": "lbfgs", "max_iter": 1500}),
    "forest": (RandomForestClassifier, {"n_estimators": 100, "max_depth": 12,
                                        "min_samples_leaf": 2, "random_state": 42, "n_jobs": 1}),
}


def encode_fold(X, train, val, config):
    preprocessor = SurveyPreprocessor(config).fit(X.iloc[train])
    return preprocessor, preprocessor.transform(X.iloc[train]), preprocessor.transform(X.iloc[val])


def run_variants(X, y, folds, variants):
    rows = []
    for name, changes in variants.items():
        config = replace(BASE, **changes)
        for k, (train, val) in enumerate(folds, 1):
            start = perf_counter()
            encoder, train_encoded, val_encoded = encode_fold(X, train, val, config)
            encode_seconds = perf_counter() - start
            for model, (classifier, parameters) in MODELS.items():
                start = perf_counter()
                estimator = classifier(**parameters).fit(train_encoded, y[train])
                row = dict(variant=name, model=model, fold=k, features=encoder.n_features_out_,
                           encode_seconds=encode_seconds, config=json.dumps(asdict(config)),
                           hyperparameters=json.dumps(estimator.get_params()))
                for part, encoded, indices in (("train", train_encoded, train), ("val", val_encoded, val)):
                    prediction = estimator.predict(encoded)
                    row[f"{part}_accuracy"] = accuracy_score(y[indices], prediction)
                    row[f"{part}_macro_f1"] = f1_score(y[indices], prediction, average="macro")
                row["model_seconds"] = perf_counter() - start
                rows.append(row)
    return pd.DataFrame(rows)


def summarize(results):
    metrics = ["train_accuracy", "train_macro_f1", "val_accuracy", "val_macro_f1", "features",
               "encode_seconds", "model_seconds"]
    return results.groupby(["variant", "model"])[metrics].agg(["mean", "std"])


def main():
    X, y, groups = separate_xy_groups(development_data())
    folds = list(grouped_cv(groups))
    out = Path("figures")
    out.mkdir(exist_ok=True)
    with threadpool_limits(limits=1):
        results = run_variants(X, y, folds, VARIANTS)
        # Combine the two strongest individual alternatives for each reference model.
        # This second stage uses the same folds and is exploratory.
        ranked = results.groupby(["model", "variant"]).val_macro_f1.mean()
        combinations = {}
        used = set()
        for model in MODELS:
            for first in ranked[model].drop("baseline").nlargest(3).index:
                finalists = [name for name in ranked[model].sort_values(ascending=False).index
                             if name not in ("baseline", first)
                             and VARIANTS[first].keys().isdisjoint(VARIANTS[name])]
                second = finalists[0]
                pair = tuple(sorted((first, second)))
                if pair not in used:
                    used.add(pair)
                    combinations[f"{model}:{'+'.join(pair)}"] = VARIANTS[first] | VARIANTS[second]
                    break
        results = pd.concat([results, run_variants(X, y, folds, combinations)], ignore_index=True)
    summary = summarize(results)
    results.to_csv(out / "preprocessing_folds.csv", index=False)
    summary.to_csv(out / "preprocessing_summary.csv")
    print(summary[["val_accuracy", "val_macro_f1", "features"]].round(4).to_string())


if __name__ == "__main__":
    main()
