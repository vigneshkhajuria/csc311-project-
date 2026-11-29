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

## Later NumPy inference

Refit the selected configuration and its corresponding encoder on the same authorized training rows. Preserve the exact fitted encoder and feature order, `MLPClassifier.coefs_` and `intercepts_` in forward layer order, and `classes_` as the probability column order. Apply each affine transform and ReLU to hidden layers, followed by the output affine transform and a numerically stable softmax. Deployment export and parity testing are separate work.

## Limitations

The same five folds guide search and estimate performance. Seed repeats retain the same held-out respondents. Earlier project work used other splits and may have exposed part of today's local reserve. The official instructor test remains unseen and may contain different vocabulary, response completeness and sport associations.
