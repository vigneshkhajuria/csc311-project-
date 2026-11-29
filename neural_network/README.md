# Sport classification with a multilayer perceptron

This package trains a three-class scikit-learn MLP on the project's canonical development split. Each fold uses its own shared survey encoder. Training and evaluation use only the 696 development responses from 232 respondents. The 174 rows assigned to the local reserve stay outside the model workflow. See the [shared preprocessing API](../PREPROCESSING.md).

## Environment and commands

Recorded versions were Python 3.14.4, NumPy 2.5.5, pandas 3.1.1, scikit-learn 1.9.1, SciPy 1.18.1, matplotlib 3.11.2 and threadpoolctl 3.8.0. Use the existing root requirements. Run these commands from the repository root.

```bash
python -m pip install -r requirements.txt
python -m neural_network.train
python -m neural_network.tune
python -m neural_network.evaluate
python -m unittest neural_network.test_mlp -v
python -m unittest discover -s tests -v
```

The baseline command also accepts `--out /tmp/mlp-baseline.csv`. Both tuning and evaluation accept `--out DIRECTORY` to reproduce the evidence elsewhere. Use the same directory for both commands. Evaluation relies on the tuning CSVs and selected configuration and retrains the selected folds for OOF metrics. Training uses one BLAS thread. Fixed seeds and recorded versions control reproducibility. Timings depend on the machine.

| File | Purpose |
| --- | --- |
| `train.py` | Baseline, fixed-budget fit, fold cache, metrics, OOF probabilities in memory and CV summary. |
| `tune.py` | Staged search, tie-breaking, seed sensitivity, fold CSV and selected configuration. |
| `evaluate.py` | Aggregate OOF metrics and confusion matrix, and all six experimental figures. |
| `test_mlp.py` | Checks the data boundary, fold fitting, shapes, probabilities, reproducibility, parameter counts and metrics. |
| `results/cv_results.csv`, `cv_summary.csv` | Per-fold training and validation evidence and means with sample standard deviations. The profile column refers to the full encoder settings in `best_config.json`. |
| `results/best_config.json`, `evaluation.json` | Exact selection settings, encoding profiles and aggregate evaluation. |
| `results/FINDINGS.md` | Search results, methodology, figures and error analysis. |

## Search and selection

The search starts with seven architectures at a shared setting. It then tunes L2 and learning rate on the two leaders, investigates five epoch budgets on the best resulting settings, compares four encodings, and checks selected parameter combinations. Repeated settings use existing scores and each encoding is cached by profile and training fold. Macro-F1 drives selection. Configurations within 0.003 macro-F1 of the highest mean are ordered by fewer trainable parameters, lower fold variability, higher validation accuracy, then higher macro-F1 and configuration ID. Two additional initialization seeds probe sensitivity on the selected model and two highest-scoring candidates. These extra seeds are a robustness check, and the selected reference run uses seed 42.

See the [selected configuration](results/best_config.json) and [findings](results/FINDINGS.md) for scores and the trade-offs behind the choice.

## Deployment candidate

The export refits the selected TF-IDF encoder and MLP from `results/best_config.json` on all 696 canonical development rows. The fitted network has widths **484 → 128 → 64 → 3** and **70,531 trainable parameters**. It uses ReLU, softmax, Adam, learning rate 0.001, batch size 64, L2 alpha 0.001 and seed 42. It completed 300 epochs and emitted the maximum-iteration warning. Export used Python 3.14.4, NumPy 2.5.5, pandas 3.1.1, scikit-learn 1.9.1, SciPy 1.18.1 and threadpoolctl 3.8.0.

Run from the repository root.

```bash
python -m neural_network.export
python -m unittest neural_network.test_deployment neural_network.test_mlp -v
python -m unittest discover -s tests -v
```

`export.py` accepts `--out DIRECTORY` to regenerate the two artifacts elsewhere. The committed candidate loads from `neural_network/artifacts/`.

| Artifact | Contents | Size |
| --- | --- | ---: |
| `mlp_model.npz` | Three float64 weight matrices and bias vectors, class and feature order, training configuration and versions | 547,557 bytes |
| `mlp_preprocessing.npz` | Fitted TF-IDF encoder, vocabulary and numeric statistics from the 696 development rows | 3,798 bytes |

Both archives load with pickle disabled. The model verifies that the encoder has the expected artifact digest and feature order. The probability columns are Baseball, Basketball, and Soccer in that order.

### Inference API

```python
from neural_network.inference import NumpyMLP
from neural_network.pred_mlp import predict_all

model = NumpyMLP.load()
# Given a raw DataFrame with the survey question headers:
# model.predict_proba(raw)              # shape (n_rows, 3), in model.classes_ order
# model.predict(raw)                    # shape (n_rows,)
# model.predict_proba_encoded(encoded)  # shape (n_rows, 3)
# model.predict_encoded(encoded)        # shape (n_rows,)
# predict_all("survey.csv")             # list[str] in CSV row order
```

Encoded matrices must use `model.feature_names_` in order. Read CSVs as strings with literal missing markers preserved if using the DataFrame API. The CSV entry point already does this. It accepts extra columns and optional labels, retains all rows, and resolves artifact paths relative to its own source. From the repository root it can also be run directly with `python -m neural_network.pred_mlp survey.csv`.

### Standalone submission and integration

```bash
python -m neural_network.stage_submission /tmp/csc311-mlp-submission
python /tmp/csc311-mlp-submission/pred.py /absolute/path/to/survey.csv
```

Stage into a new or empty directory. The resulting package contains `pred.py`, `inference.py`, `preprocessing.py`, and both NPZ files under `artifacts/`. Keep this layout. It runs with Python 3.10 or later and compatible NumPy and pandas. Import `predict_all` from the staged `pred.py` for the course entry point.

The staged package was **570,825 bytes**, below the 10 MB limit. In the test environment, 60 predictions took **0.295 s** from a fresh Python process, of which **0.014 s** was inside `predict_all` including loading the artifacts and CSV. The standalone test ran from a different directory with ML imports and network use blocked. Against scikit-learn on 696 development rows and two synthetic rows, the largest absolute probability difference was **0.0** in the recorded run (tolerance `1e-12`), with **100% label agreement**. This comparison measures numerical parity.

If the group selects this MLP, use the staged files as the submission package. Perform the group's agreed final evaluation before any optional refit on the full released training dataset. If the group authorizes that refit, train and export the paired encoder and model together, then repeat parity and standalone checks on the resulting package.

## Limitations

The same five folds guide search and estimate performance. Seed repeats retain the same held-out respondents. Earlier project work used other splits and may have exposed part of today's local reserve. The official instructor test remains unseen and may contain different vocabulary, response completeness and sport associations.
