# CSC311 Machine Learning Project

3-class sport classifier (Soccer / Baseball / Basketball) built from student survey responses, for
the CSC311 course project (see `docs/CSC311_Project_Instructions.pdf`).

## Setup (command line)

```bash
python3 -m venv venv
source venv/bin/activate       # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Setup (IntelliJ IDEA)

A `venv/` with all dependencies already installed and `.idea/` project files are included, so:

1. Open this folder in IntelliJ IDEA (`File > Open`, pick `csc311-project/`).
2. If it doesn't pick up the interpreter automatically: `File > Project Structure > SDKs > +
   > Add Existing Environment`, point it at `venv/bin/python` (or `venv/bin/python3`) inside this
   folder, then set it as the project SDK.
3. Two run configurations are preconfigured in the dropdown next to the Run button: **eda** (runs
   `eda.py`) and **project_baseline** (runs `project_baseline.py`). Just hit Run.
4. You can also just right-click any `.py` file and choose "Run".

`venv/` isn't committed (each machine should have its own), so if you clone fresh, recreate it with
the command-line steps above before opening the run configurations.

## Repo layout

```
data/        csc311_project_training_202609.csv - the training data (one row per student per sport)
docs/        CSC311_Project_Instructions.pdf     - course-provided project instructions
eda.py                                           - Data Exploration milestone (EDA, audit table, figures)
pred.py                                          - our submission script (edit this; must keep predict_all)
pred_example.py                                  - course-provided template, left untouched for reference
project_baseline.py                              - course-provided kNN baseline, left untouched for reference
references.bib                                    - citations for the report
```

Running `eda.py` writes the audit table and the three figures to `figures/` (gitignored —
regenerate it by running the script; it takes a couple of seconds).

## Workflow

- Run `eda.py` (from IntelliJ, or `python3 eda.py` from the repo root) to reproduce the EDA. It
  reserves a student-level local test split (seed 42, 80/20) before computing anything, prints the
  audit table and findings, saves three figures + the audit table to `figures/`, and pops up the
  figures on screen at the end.
- `python3 project_baseline.py` runs the course-provided kNN baseline end to end.
- Build and tune models anywhere you like (new notebooks, new `.py` files) — only `pred.py` needs to
  match the submission format (`predict_all(filename) -> list[str]`). Keep track of what you tried
  and the validation score it got, so the Methodology/Results sections are easy to write later.
- `pred.py` may only import the standard library, numpy, and pandas (no sklearn/PyTorch/TensorFlow
  at prediction time) — train with whatever you want, then save the learned parameters to a file and
  have `pred.py` load them at runtime.

## Shared preprocessing

Model developers can use `data_split.py` for the canonical seed-42, respondent-level
development split and five grouped folds. Fit `SurveyPreprocessor` from `preprocessing.py`
on each fold's training rows and reuse it for validation and prediction.

- [Pipeline API, model examples and reproduction commands](PREPROCESSING.md)
- [Independent development data exploration](docs/EDA_FINDINGS.md)
- [Preprocessing decisions and grouped CV results](docs/PREPROCESSING_DECISIONS.md)

## Naive Bayes (branch `naive-bayes`)

Tuned on the shared preprocessing interface, development rows only, with the team's `grouped_cv` folds (the reserved respondents were used only once, for the final internal test score).

| | |
| --- | --- |
| Final model | Complement NB, `alpha=0.3` |
| Encoder config | interface defaults except `text_weight="tfidf"`, `min_df=2`, `max_terms=300`, `scale_numeric=False` (684 features) |
| CV accuracy (5 team folds) | **92.2 ± 1.4 %** (macro-F1 92.3 ± 1.4 %, log loss 0.244) |
| Honest estimate | **about 91 %** on three other shuffled grouped splits (the 92.2 % was selected on the team folds) |
| Internal test (174 reserved rows, scored once) | **91.4 % accuracy, 91.5 % macro-F1** |
| CV training accuracy | 94.7 % (slight overfitting) |
| Untuned default | about 89 % |

All four NB variants (Multinomial, Complement, Bernoulli, Gaussian) were tuned the same way and are statistically tied (91.9-92.3 %). Full statistics, per-class results, the decision log and the reasoning for every choice are in [docs/NAIVE_BAYES.md](docs/NAIVE_BAYES.md).

```bash
python nb_tune.py     # ~70 s: variant x preprocessing x smoothing search -> results/naive_bayes/all_trials.csv
python nb_final.py    # stats, stability check, figures, numpy-only export -> results/naive_bayes/
python nb_internal_eval.py   # CV training accuracy + one-time internal test evaluation -> results/naive_bayes/internal_eval.json
```

`results/naive_bayes/export/` holds `survey_params.npz`, `nb_params.npz` and `nb_predict.py`, a numpy/pandas-only predictor that matches scikit-learn to 1e-14. To use NB in `pred.py`, bundle those with `preprocessing.py` (about 20 KB of model files).

## Before submitting

Per the course instructions, `code.zip` should contain the `.py`/`.ipynb` files used to develop the
final model, **excluding** the `data/` folder.
