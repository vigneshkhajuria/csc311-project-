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

## Before submitting

Per the course instructions, `code.zip` should contain the `.py`/`.ipynb` files used to develop the
final model, **excluding** the `data/` folder.
