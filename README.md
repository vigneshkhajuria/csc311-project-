# CSC311 Machine Learning Project

3-class sport classifier (Soccer / Baseball / Basketball) built from student survey responses, for
the CSC311 course project (see `docs/CSC311_Project_Instructions.pdf`).

## Setup

```bash
python3 -m venv venv
source venv/bin/activate       # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Repo layout

```
data/        csc311_project_training_202609.csv - the training data (one row per student per sport)
notebooks/   data_exploration.ipynb             - Data Exploration milestone (EDA, audit table, figures)
docs/        CSC311_Project_Instructions.pdf     - course-provided project instructions
pred.py                                          - our submission script (edit this; must keep predict_all)
pred_example.py                                  - course-provided template, left untouched for reference
project_baseline.py                              - course-provided kNN baseline, left untouched for reference
references.bib                                    - citations for the report
```

## Workflow

- Run `jupyter notebook notebooks/data_exploration.ipynb` (or open it in VS Code/Colab) to reproduce
  the EDA. It reserves a student-level local test split (seed 42, 80/20) before computing anything,
  and only touches the development rows.
- `python3 project_baseline.py` runs the course-provided kNN baseline end to end.
- Build and tune models anywhere you like (new notebooks, new `.py` files) — only `pred.py` needs to
  match the submission format (`predict_all(filename) -> list[str]`). Keep track of what you tried
  and the validation score it got, so the Methodology/Results sections are easy to write later.
- `pred.py` may only import the standard library, numpy, and pandas (no sklearn/PyTorch/TensorFlow
  at prediction time) — train with whatever you want, then save the learned parameters to a file and
  have `pred.py` load them at runtime.

## Before submitting

Per the course instructions, `code.zip` should contain the `.py`/`.ipynb` files used to develop the
final model, **excluding** the `data/` folder.
