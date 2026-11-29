# Shared survey preprocessing

Use `data_split.py` for the canonical respondent split and `preprocessing.py` for the dense, fold-fitted feature matrix shared by the three model families.

## Setup and reproduction

Run from the repository root with Python 3.10 or later.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python eda_independent.py
python preprocessing_experiments.py
python -m unittest discover -s tests -v
```

The EDA command prints Markdown and writes `figures/development_distributions.png`. Redirect stdout to a local path if a report file is needed. The experiment writes `figures/preprocessing_folds.csv` and `figures/preprocessing_summary.csv`. The fold CSV includes exact configurations and estimator parameters, all four train/validation metrics, dimensions, and timings. The summary gives means and sample standard deviations across the five folds. Measured results and design decisions are linked below. [EDA findings](docs/EDA_FINDINGS.md) · [Preprocessing decisions](docs/PREPROCESSING_DECISIONS.md)

## Public API

| Function or property | Contract |
| --- | --- |
| `load_training_data(path=DATA_FILE)` | Reads the training CSV as strings, retaining literal missing markers. Validates the exact training schema and one row per label per respondent. The default path is relative to the module. |
| `respondent_split(frame)` | Returns `(dev_positions, reserved_positions)` as integer arrays in source order. Reproduces first-seen unique IDs permuted with NumPy `default_rng(42)`, with the first rounded 20% reserved. |
| `development_data(path=DATA_FILE)` | Loads the source and returns the 696 canonical development rows with a reset index. |
| `separate_xy_groups(frame)` | Returns `(X, y, groups)`. `X` is a DataFrame with 12 named question columns. `y` and `groups` are aligned one-dimensional NumPy arrays. |
| `grouped_cv(groups)` | Yields five `(train, validation)` integer-position pairs using sklearn `GroupKFold`. Use them with `X.iloc` and NumPy indexing. |
| `PreprocessingConfig(...)` | Immutable options listed below. |
| `SurveyPreprocessor(config=None)` | Constructs an unfitted encoder. `config` defaults to `PreprocessingConfig()`. |
| `fit(X)` | Learns parameters from a nonempty raw training DataFrame and returns the encoder. |
| `transform(X)` | Uses fitted parameters to return a finite `float64` array shaped `(len(X), n_features_out_)`, in input row order. |
| `get_feature_names_out()` | Returns a one-dimensional string array aligned with matrix columns. |
| `n_features_out_` | Number of columns in a fitted encoder. |
| `save(path)` / `SurveyPreprocessor.load(path)` | Writes or restores a versioned compressed NPZ with UTF-8 JSON data. Loading disables pickle. |

Use the actual question headers in `FEATURE_COLUMNS`. Column order in the input is arbitrary. ID, label and other extra columns are ignored and may be omitted. Required question columns must be present, including columns whose values are all missing. Output follows survey question order, then lexicographically sorted fitted options or terms within a question, except for Likert one-hot levels, which follow scale order. A configured missingness indicator follows each field's block. Reuse the same fitted artifact to keep column names and dimensions aligned with the model.

## Grouped CV with all three model families

This development example uses fixed illustrative model settings. The preprocessing comparison used its own fixed reference estimator settings. Instantiate the encoder and each estimator for every fold. Apply the same discipline when tuning model parameters, and use a group-aware validation split if you implement MLP early stopping.

```python
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.neural_network import MLPClassifier
from threadpoolctl import threadpool_limits

from data_split import development_data, grouped_cv, separate_xy_groups
from preprocessing import SurveyPreprocessor

X, y, groups = separate_xy_groups(development_data())
models = {
    "softmax": lambda: LogisticRegression(C=1.0, solver="lbfgs", max_iter=1500),
    "forest": lambda: RandomForestClassifier(n_estimators=100, random_state=42),
    "mlp": lambda: MLPClassifier(hidden_layer_sizes=(32,), max_iter=400,
                                alpha=0.01, random_state=42),
}
with threadpool_limits(limits=1):
    for fold, (train, val) in enumerate(grouped_cv(groups), 1):
        prep = SurveyPreprocessor().fit(X.iloc[train])
        train_features = prep.transform(X.iloc[train])
        val_features = prep.transform(X.iloc[val])
        for name, create in models.items():
            model = create().fit(train_features, y[train])
            predicted = model.predict(val_features)
            print(fold, name, accuracy_score(y[val], predicted),
                  f1_score(y[val], predicted, average="macro"))
```

Development has 232 respondents and the reserved split has 58. Keep three rows per respondent together. All observations, including the seven fully blank development rows, participate in CV. Retain validation and inference rows. Choose configuration and model settings using development folds only. For a model trained on the complete development set after selection, refit preprocessing on the same development rows used for model training. This run used the reserved rows only to verify partition membership, schema and respondent/label structure. Historical splits mean that the local reserve has potentially been used in earlier project work. The instructor's test set remains unseen.

## Configuration

| Option | Default | Alternatives |
| --- | --- | --- |
| `likert` | `"ordinal"` | `"onehot"` for five fixed levels. Missing or unseen levels yield zero in those five columns, plus the optional missing flag. |
| `text_weight` | `"binary"` | `"count"` or `"tfidf"`. TF-IDF uses smoothed training document frequency with L2 normalization per field and row. |
| `word_ngrams` | `1` | `2` adds adjacent word bigrams. |
| `song_chars` | `False` | `True` replaces song word features with character 3–4-grams of normalized token strings. |
| `min_df`, `max_terms` | `3`, `150` | Training document count floor and vocabulary cap per text field. Tied counts use lexical order. |
| `colour` | `"palette"` | `"text"` learns regular text features. The palette recognizes multiple colour words and adds an other column for text without any recognized colour. |
| `price` | `"log"` | `"raw"` uses the nominal amount. `"clip"` caps amounts at the training 95th percentile. |
| `missing_indicators` | `True` | `False` omits the indicators. |
| `scale_numeric` | `True` | `False` leaves numeric values in their selected representation. |
| `min_option_fraction` | `0.0` | A value such as `0.05` removes checkbox options outside 5–95% training prevalence. |

Start with the defaults for all three families. `PreprocessingConfig(missing_indicators=False)` is a comparison worth repeating with the team's tuned forest. `PreprocessingConfig(min_df=5, max_terms=75)` reduces model input width if artifact or training size matters. The linear reference and forest offer exploratory evidence, and the MLP example verifies integration.

Training learns plausible-value medians (zero fallback when a field has no observed training values), scaling moments after filling, price cap when enabled, option masks, vocabulary and any IDF weights. Numerical missingness includes invalid values. One-hot Likert missing values, absent multi-select responses and absent text have zero-valued feature blocks. Unseen checkbox values and text tokens are ignored. For palette encoding, an unrecognized but present colour response can activate the other column.

## Serialization and prediction integration

Save the encoder used to train the corresponding estimator. This example measures the export on development data and checks a 60-row batch with no labels.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from data_split import development_data, separate_xy_groups
from preprocessing import SurveyPreprocessor

X, _, _ = separate_xy_groups(development_data())
encoder = SurveyPreprocessor().fit(X)
with TemporaryDirectory() as folder:
    artifact = Path(folder) / "survey_params.npz"
    encoder.save(artifact)
    restored = SurveyPreprocessor.load(artifact)
    batch = X.iloc[:60]
    np.testing.assert_array_equal(restored.transform(batch), encoder.transform(batch))
    print(artifact.stat().st_size, restored.n_features_out_)
```

For submission, bundle `preprocessing.py` and the fitted NPZ alongside the model files and `pred.py`. In `predict_all(filename)`, read the input with `pd.read_csv(filename, keep_default_na=False, dtype=str)`, resolve artifacts relative to the script's directory, call the loaded encoder's `transform`, and apply the corresponding NumPy prediction logic. Preserve the returned row order when making the required list of labels. The preprocessing module imports only Python standard libraries, NumPy and pandas. The full prediction package must fit within 10 MB.

The price parser compares nominal amounts and assumes no exchange rate. Locale-specific decimal commas, vague amounts and multiple scenarios are generally unavailable as a scalar feature. Vocabulary and masks can differ across folds. The reported CV scores use the same folds for development and comparison, and the official evaluation population may differ from the student sample.
