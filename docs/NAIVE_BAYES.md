# Naive Bayes: results and decisions (shared preprocessing interface)

Built on `data_split.py` + `preprocessing.py` from `main`. Development rows only (696 rows, 232 respondents), the team's `grouped_cv` folds, encoder re-fit on the training part of every fold. **The reserved respondents were not used for any tuning or selection; they were scored exactly once, after the model was fixed (section 0).**
Selection metric: mean validation **macro-F1** (accuracy as tie-break). Files: `nb_tune.py` (search), `nb_final.py` (stats, figures, export); outputs in `results/naive_bayes/`.

## 0. Standardized metrics (team checklist)

Shared infrastructure: seed-42 80/20 respondent split (696 development / 174 reserved rows), five-fold `GroupKFold`, preprocessing fitted separately inside each training fold. Model: **Complement NB**, `alpha=0.3`, encoder = interface defaults except `text_weight="tfidf"`, `min_df=2`, `max_terms=300`, `scale_numeric=False`.

| Required metric | Naive Bayes |
| --- | --- |
| Mean CV training accuracy | **94.7 % ± 0.7** (folds: 94.6, 93.9, 95.5, 94.3, 95.3) |
| Mean CV validation accuracy ± SD | **92.2 % ± 1.4** |
| Mean CV validation macro-F1 ± SD | **92.3 % ± 1.4** |
| Individual validation fold scores (accuracy / macro-F1) | 94.3, 90.8, 91.3, 92.8, 92.0 / 94.3, 90.8, 91.2, 92.8, 92.1 |
| Internal test accuracy (174 reserved rows, scored once) | **91.4 %** |
| Internal test macro-F1 | **91.5 %** |
| Per-class precision / recall / F1 | CV (pooled out-of-fold) in section 1; internal test below |
| Confusion matrix | CV in section 1; internal test below |
| Log loss | validation 0.244; internal test 0.291 |
| Selected hyperparameters | `alpha=0.3`; encoder options above; search = 4 NB variants x one-at-a-time preprocessing options x smoothing grid (section 2) |

Training accuracy (94.7 %) is about 2.5 points above validation (92.2 %), so the model overfits only slightly. The internal test score (91.4 %) agrees with the shuffled-fold estimate (about 91 %); the 174-row test set is small (58 respondents), so treat one point of difference as noise.

Internal test per-class results and confusion matrix (rows = true, columns = predicted):

| Class | Precision | Recall | F1 |
| --- | --- | --- | --- |
| Baseball | 86.9 | 91.4 | 89.1 |
| Basketball | 88.5 | 93.1 | 90.8 |
| Soccer | 100.0 | 89.7 | 94.5 |

| | Baseball | Basketball | Soccer |
| --- | --- | --- | --- |
| **Baseball** | 53 | 5 | 0 |
| **Basketball** | 4 | 54 | 0 |
| **Soccer** | 4 | 2 | 52 |

Reproduce with `python nb_internal_eval.py` (after `nb_tune.py` and `nb_final.py`); output in `results/naive_bayes/internal_eval.json`.

## 1. Headline numbers (use these for the team comparison)

Final model: **Complement NB**, smoothing `alpha=0.3`, encoder config = interface defaults except `text_weight=tfidf, min_df=2, max_terms=300, scale_numeric=False` (684 features).

| Metric (5 team folds, mean ± SD) | Value |
| --- | --- |
| Validation accuracy | **92.2 ± 1.4 %** |
| Validation macro-F1 | **92.3 ± 1.4 %** |
| Validation log loss | 0.244 |
| Training macro-F1 | 94.7 % |
| Per-fold accuracy | 94.3, 90.8, 91.3, 92.8, 92.0 |
| Per-fold macro-F1 | 94.3, 90.8, 91.2, 92.8, 92.1 |

**Honest estimate for unseen data: about 91.0 %.** The 92.2 % above was selected on these same folds (720 configuration-and-smoothing combinations were scored), so it is a little optimistic. Re-scoring the *same chosen model* on three other shuffled grouped 5-fold splits (not used for selection) gave macro-F1 90.9, 91.2, 90.8 % (mean 91.0 %). The untuned interface-default Multinomial NB scored 89.5 % on the team folds and 89.1 % on those shuffles, so tuning helped by about 2 points consistently.

Per-class (pooled out-of-fold predictions, 696 rows):

| Class | Precision | Recall | F1 |
| --- | --- | --- | --- |
| Baseball | 89.3 | 93.5 | 91.4 |
| Basketball | 93.2 | 94.0 | 93.6 |
| Soccer | 94.5 | 89.2 | 91.8 |

Confusion matrix (rows = true, columns = predicted; Baseball, Basketball, Soccer):

| | Baseball | Basketball | Soccer |
| --- | --- | --- | --- |
| **Baseball** | 217 | 7 | 8 |
| **Basketball** | 10 | 218 | 4 |
| **Soccer** | 16 | 9 | 207 |

Soccer has the lowest recall (89.2 %): 16 Soccer rows are called Baseball and 9 Basketball, typically answers with little distinctive content.

## 2. Decisions and why (for the Methodology section)

1. **Why Naive Bayes fits this data.** After encoding there are about 450-700 sparse columns (multi-hot options, word indicators, flags) for roughly 560 training rows per fold. NB sums one small piece of evidence per feature and has almost no capacity to overfit, which suits many weak signals. Training macro-F1 (94.7 %) is close to validation (92.3 %): the model barely overfits.
2. **Which NB variant.** Multinomial and Complement NB model non-negative counts/weights (text); Bernoulli NB models presence/absence; Gaussian NB models continuous values. The four are not interchangeable on mixed features, so each got the *same* tuning procedure (own start point, own smoothing grid, same one-at-a-time preprocessing search) before comparing:

| Variant | CV macro-F1 | CV accuracy | Smoothing | Changes from interface defaults |
| --- | --- | --- | --- | --- |
| Multinomial NB | 92.2 ± 3.0 | 92.2 ± 3.0 | alpha=0.3 | likert=onehot, text_weight=tfidf, min_df=2, max_terms=300, scale_numeric=False |
| Complement NB (chosen) | 92.3 ± 1.4 | 92.2 ± 1.4 | alpha=0.3 | text_weight=tfidf, min_df=2, max_terms=300, scale_numeric=False |
| Bernoulli NB | 92.1 ± 3.8 | 92.1 ± 3.8 | alpha=3 | colour=text, price=raw |
| Gaussian NB | 91.9 ± 2.2 | 91.8 ± 2.2 | var_smoothing=1e-07 | text_weight=tfidf, word_ngrams=2, min_df=2, max_terms=300, price=raw, scale_numeric=False |

   All four are within 0.4 points, far less than the fold SD (1.4-3.8), so **they are statistically tied**. We chose Complement NB by the rule fixed in advance (highest mean macro-F1, tie-break accuracy); it also has the lowest fold-to-fold spread. Multinomial NB, the textbook form, is equivalent in practice; either can be named in the report, as long as the tie is stated.
3. **Smoothing alpha = 0.3.** Chosen from {0.01, 0.03, 0.1, 0.3, 1, 3} by validation macro-F1. Too small trusts rare words too much (train 95 % vs validation 90 %); too large washes out the evidence (validation falls again). The optimum is interior to the grid (figure `smoothing_curve.png`).
4. **Preprocessing choices** (search = start from interface defaults, try each option alone with the smoothing re-tuned, keep a change only if mean CV macro-F1 *strictly* improves, two passes). Effect of each single change on the final variant (points of macro-F1 vs. the start config; figure `preprocessing_effects.png`):

| Change tried | Macro-F1 after | Change |
| --- | --- | --- |
| vocabulary: {'min_df': 2, 'max_terms': 300} | 91.55 | +2.19 |
| text_weight: {'text_weight': 'tfidf'} | 91.08 | +1.72 |
| word_ngrams: {'word_ngrams': 2} | 90.80 | +1.45 |
| vocabulary: {'min_df': 3, 'max_terms': 75} | 90.37 | +1.02 |
| colour: {'colour': 'text'} | 90.34 | +0.98 |
| vocabulary: {'min_df': 5, 'max_terms': 75} | 90.23 | +0.88 |
| likert: {'likert': 'onehot'} | 90.05 | +0.70 |
| min_option_fraction: {'min_option_fraction': 0.05} | 89.91 | +0.55 |
| song_chars: {'song_chars': True} | 89.35 | +0.00 |
| text_weight: {'text_weight': 'count'} | 89.33 | -0.02 |
| missing_indicators: {'missing_indicators': False} | 88.70 | -0.65 |
| price: {'price': 'clip'} | 80.17 | -9.18 |
| price: {'price': 'raw'} | 78.62 | -10.73 |

   Kept: **`scale_numeric=False`** (required: Multinomial/Complement NB reject negative inputs and standardized columns are negative), **`text_weight="tfidf"`** (down-weights words used in many answers), **larger vocabulary `min_df=2, max_terms=300`** (NB handles many sparse words well and each rare word like a song or food term adds evidence). Kept as default: log price (`raw` and `clip` lose 9-11 points here, because without scaling a price in the thousands swamps the 0/1 features; log keeps it comparable), missing-value flags (removing them loses 0.6 points), palette colour, ordinal Likert, unigrams. Bigrams and `colour="text"` helped when tried alone at the start, but did not improve the score on top of the changes already kept (the search only keeps a change that strictly improves the current best).
5. **Fair comparison with the other families.** Tune each family on the *same* `grouped_cv` folds with the same metric before comparing, and compare the 91.0 % shuffled-fold figure, or re-score every family on the same shuffled splits, rather than a number that was selected on the team folds. The interface docs report untuned fixed-parameter results (logistic 91.4 %, forest 90.9 %); those are not comparable with a tuned figure.
6. **Limitations to mention.** 720 configuration-and-smoothing combinations scored on the same five folds, so the headline score is optimistic by roughly 1 point (see the shuffled-fold check). Folds share training data, so SDs are not confidence intervals. Songs and cultural references may behave differently in the instructor's population. All scores are plain per-row predictions with no per-student post-processing. The reserved rows were scored once, after selection, and must not be used to tune further (the interface docs note the local reserve may overlap earlier project work).

## 3. Using it (interface + submission)

```python
from data_split import development_data, grouped_cv, separate_xy_groups
from preprocessing import SurveyPreprocessor, PreprocessingConfig
from sklearn.naive_bayes import ComplementNB

X, y, groups = separate_xy_groups(development_data())
cfg = PreprocessingConfig(text_weight="tfidf", min_df=2, max_terms=300, scale_numeric=False)
for train, val in grouped_cv(groups):
    prep = SurveyPreprocessor(cfg).fit(X.iloc[train])
    model = ComplementNB(alpha=0.3).fit(prep.transform(X.iloc[train]), y[train])
    print(model.score(prep.transform(X.iloc[val]), y[val]))
```

Submission files (in `results/naive_bayes/export/`): `preprocessing.py` (repo root), `survey_params.npz` (encoder fit on all 696 development rows, 5,004 bytes), `nb_params.npz` (14,963 bytes), and `nb_predict.py` (numpy/pandas-only `predict_proba` and `predict_all`; matches scikit-learn to 1e-14 and predicts 696 rows in 0.05 s).
