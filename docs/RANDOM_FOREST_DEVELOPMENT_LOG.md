# CSC311 — Random forest development and evaluation log

**Purpose:** Evidence handover for the final report writer, parallel to `MLP_DEVELOPMENT_LOG.md`. It records every random-forest experiment, every decision and the reason behind it, the standardized comparison metrics, and the one frozen internal-test result. It is not the final report.

**Code and evidence (uncommitted, in `random_forest/`):** `common.py` (fold harness, selection rule), `tune.py` (staged search), `evaluate.py` (OOF and frozen reserve scoring), `figures.py` (tuning curves, confusion matrix, size check). Results are in `random_forest/results/`: `cv_results.csv` (one row per fold fit, 1,110 rows), `best_config.json`, `evaluation.json`, `test_results.json`, `size_check.json`, `tuning_curves.png`, `confusion_matrix_oof.png`, plus the `grid.log` console output.

## 1. Executive summary

A random forest (bagged CART trees, Gini impurity) was tuned on the shared seed-42 respondent split. It used five-fold GroupKFold over the 696 development rows, with `SurveyPreprocessor` refitted inside each training fold. The sklearn-default forest (100 trees, unlimited depth, √d features) reached **0.9178 ± 0.0217** validation macro-F1. The search followed the proposal's grid: 180 configurations, plus 14 boundary extensions, a 10-profile encoder comparison, a 9-fit encoder retune and 8 seed-sensitivity runs. That is 222 evaluations and 1,110 fold fits. The selected forest has **300 trees, no depth limit, min_samples_leaf = 1 and max_features = log2(d)** (about 8 of about 444 features per split), with the shared default encoder. It reaches **92.51% ± 2.69 pp accuracy and 0.9248 ± 0.0273 macro-F1** in CV, and its seed-averaged macro-F1 is 0.9219. Refitted on all 696 development rows and frozen, it correctly classified **157/174 reserved rows (90.23% accuracy, 0.9022 macro-F1, log loss 0.4356)**. The exported forest is about 0.72 MB compressed, so it fits the 10 MB limit.

**No team-wide winner is declared here.** On the common protocol the forest and the MLP are effectively tied. Their CV macro-F1 is 0.9248 vs 0.9221, and both score 157/174 on the reserve. See section 8.

## 2. Inputs followed

| Source | What it fixed for this work |
|---|---|
| `README.md` | Use `data_split.py` for the canonical split and folds; fit `SurveyPreprocessor` per fold; `pred.py` may only use stdlib/numpy/pandas, and the package must stay under 10 MB. |
| `PREPROCESSING.md`, `docs/PREPROCESSING_DECISIONS.md` | Start from `PreprocessingConfig()`. Retest the "no missing flags" variant with the tuned forest. Instantiate a fresh encoder and estimator in every fold. Choose settings on development folds only. |
| Proposal §2 (Planned Methodology) | RF uses bootstrap and Gini. Grid: trees {100, 300, 500}, max depth {5, 10, 20, 30, None}, min leaf {1, 2, 5, 10}, max features {√d, log2 d, 0.2}. Select on mean CV macro-F1. Extend a range when the best value lies on its edge. Plot train/val curves against the main setting. Report accuracy, macro-F1, per-class P/R/F1, the confusion matrix and log loss. Test once at the end. |
| Standardized-metrics brief (image) | The metric list in section 7, with seed 42, an 80/20 respondent split, 696/174 rows, five-fold GroupKFold, and preprocessing fitted inside each training fold. |
| Course instructions | All three families must be tuned before choosing. Report at least one metric beyond accuracy. Give a single-number test estimate. Meet the `pred.py` constraints. |

## 3. Decision record

Each row gives the decision, the reason, and the evidence it rests on.

| # | Decision | Why |
|---|---|---|
| D1 | Use the shared seed-42 80/20 respondent split and GroupKFold(5), not the proposal's seed-311 70/15/15 split. | The README and shared docs replaced the proposal split so that all three families are compared on identical folds. Keeping a student's three rows together stops the model from recognising the respondent instead of the sport. |
| D2 | Refit `SurveyPreprocessor` on each fold's training rows only. Cache the matrices per profile and fold. | Medians, scaling, vocabulary and option masks must not see validation rows, as the shared protocol requires. The encoder is deterministic, so caching changes nothing except run time. |
| D3 | Keep all 696 rows, including the 7 fully blank rows. | This is the shared protocol. Those 7 rows encode to identical vectors with different labels, so no model can fit them all. They explain why training accuracy tops out at 99.43% for every flexible forest (verified directly). |
| D4 | Fix `criterion="gini"` and `bootstrap=True`. Leave `class_weight=None` and `min_samples_split=2`. | The proposal fixes Gini and bootstrap. The classes are exactly balanced (232 per class), so class weights would have no effect. `min_samples_split` overlaps with `min_samples_leaf`, which was tuned, and the proposal does not list it. |
| D5 | Use mean validation macro-F1 as the primary criterion, and report accuracy and log loss alongside. | This follows the proposal. Macro-F1 prevents one weak class from hiding behind the others. Accuracy is the graded metric and, with balanced classes, agrees closely with macro-F1. |
| D6 | Treat configurations within 0.003 macro-F1 of the best as near-ties. Among them prefer fewer mean tree nodes, then lower fold SD, then higher accuracy. | The proposal said "within about one SD, prefer the simpler model". The fold SD here is about 0.02–0.03, so 81 of 180 grid configurations would count as ties and the rule would choose almost nothing. A margin of 0.003 matches the MLP log's rule, so the two families are judged the same way. Node count is the natural complexity measure for a forest, and it drives the size of the deployed file. |
| D7 | Run the full proposal grid rather than a random or staged search. | It costs about 900 fold fits at 0.2–1 s each, which is cheap. A full grid shows interactions; for example, depth only matters when leaves are small. |
| D8 | Extend max_features below log2 (to 3 and 5), fill the gap between log2 and √d (12 and 16), and extend trees to 1000. | The grid winner sat on three edges: leaf = 1, max_features = log2 (the smallest) and trees = 500 (the largest). Leaf = 1 is the smallest legal value, so it cannot be extended. Max depth was not on a meaningful edge: depth 30 and None build nearly the same trees (178,722 vs 184,527 nodes). |
| D9 | Select `t300_dNone_l1_flog2` in stage 1. | The top seed-42 score was `t500_d30_l1_flog2` at 0.9266. Under D6, `t300_dNone_l1_flog2` (0.9248) is within 0.003 and has 38% fewer nodes (110,934 vs 178,722). No-depth-limit is also the simpler parameterisation. The extensions found nothing better: the best was log2 with 1000 trees at 0.9236. |
| D10 | Compare 10 encoder profiles using the stage-1 forest. | The shared default encoder was chosen with an untuned reference forest (100 trees, depth 12, leaf 2), so the forest needed its own check. The shared docs specifically asked for a retest of "no missing flags". |
| D11 | Keep the default encoder. Reject "no missing flags". | The default scored best (0.9248). No missing flags fell to 0.9162 (−0.0086), which reverses the +0.007 gain the docs saw with the untuned reference forest. The song-missingness flag is useful once trees are fully grown. |
| D12 | Retune the strongest alternative encoders (counts, raw price, no flags) over {300, 500} trees × {log2, √d}. | Stage-1 hyperparameters were tuned on the default encoder, which biases the comparison in its favour. Each alternative got a small retune of its own. The best was counts at 0.9250, a tie with the default and below the stage-1 maximum of 0.9266. With no gain, the shared default stays, which also keeps all three families on the same encoder. |
| D13 | Re-run four finalists with seeds 7 and 311, keeping the folds fixed. | Forest randomness alone moves macro-F1 by about 0.005, which is the same size as the gaps between finalists. Seed averages show whether the ranking is real. |
| D14 | Freeze the selection before touching the reserve. | The selected forest also had the best three-seed mean (0.9219) and the smallest seed range (0.9204–0.9248). The seed-42 leader averaged 0.9216, its unlimited-depth twin 0.9187 and the √d alternative 0.9165. The selection was written to `best_config.json` before reserve scoring. |
| D15 | Refit the encoder and forest on all 696 development rows, then score the 174 reserve rows once. | This follows the proposal and the shared protocol. More training data should help, and a single look at the reserve keeps the estimate honest. Nothing was retuned afterwards. |
| D16 | Accept log2 despite its worse log loss. | log2 gives validation log loss 0.44, against 0.37 for √d and 0.37 for 0.2d, because smaller feature subsets produce less confident but noisier trees. Macro-F1 is the stated selection metric, and the graded metric is hard-label accuracy. Log loss would matter if the team averaged probabilities across models; the trade-off is recorded in section 6.3. |

## 4. Training and validation protocol

- Data: 870 rows from 290 respondents. The seed-42 respondent split gives **696 development rows (232 respondents)** and **174 reserve rows (58 respondents)**, with each class equally represented. Respondent sets are disjoint (asserted in code).
- CV: `data_split.grouped_cv`, which is five-fold GroupKFold on respondent ID. Folds have 555–558 training rows and 138–141 validation rows, with all three rows of a respondent in the same fold.
- Encoding: `SurveyPreprocessor(PreprocessingConfig())` is fitted per training fold, giving 433–454 features per fold (mean 444.4 ± 7.7). On the full development set it gives 484 features.
- Estimator: `sklearn.ensemble.RandomForestClassifier` (scikit-learn 1.9.1) with Gini impurity, bootstrap sampling and `random_state=42`. Probabilities are the mean of the per-tree leaf class fractions, and the predicted class is the argmax. Class order is Baseball, Basketball, Soccer.
- Hyperparameter scale: `max_features="log2"` gives int(log2 d), which is 8 for d between 433 and 484. `"sqrt"` gives about 21, and 0.2 gives about 89.
- SDs are sample SDs across the five folds. They describe fold-to-fold variation and are not confidence intervals, because the folds share training data.
- Environment: Python 3.13, NumPy 2.5.3, pandas 3.0.5, scikit-learn 1.9.1, single BLAS thread, `n_jobs=2`.

## 5. Baseline

The sklearn-default forest from the README example: 100 trees, `max_depth=None`, `min_samples_leaf=1`, `max_features="sqrt"`, seed 42, default encoder.

| Train acc. | Val. acc. | Val. macro-F1 | Val. log loss | Mean nodes |
|---:|---:|---:|---:|---:|
| 0.9943 ± 0.0023 | 0.9180 ± 0.0219 | 0.9178 ± 0.0217 | 0.3726 ± 0.0394 | 26,184 |

For reference, the untuned forest in `PREPROCESSING_DECISIONS.md` (100 trees, depth 12, leaf 2) scored 0.909.

## 6. Hyperparameter search

### 6.1 Stage 1: proposal grid (180 configurations × 5 folds, default encoder, seed 42)

Grid macro-F1 ranged from 0.8799 (`t300_d5_l10_f0.2`) to 0.9266 (`t500_d30_l1_flog2`). Top configurations:

| Config (trees_depth_leaf_features) | Train macro-F1 | Val. acc. | Val. macro-F1 | Val. log loss | Mean nodes |
|---|---:|---:|---:|---:|---:|
| t500_d30_l1_flog2 | 0.9943 | 0.9266 | 0.9266 ± 0.0206 | 0.4418 | 178,722 |
| **t300_dNone_l1_flog2 (selected)** | 0.9943 | 0.9251 | 0.9248 ± 0.0273 | 0.4395 | 110,934 |
| t500_dNone_l1_flog2 | 0.9943 | 0.9237 | 0.9235 ± 0.0228 | 0.4389 | 184,527 |
| t300_d30_l1_flog2 | 0.9943 | 0.9222 | 0.9220 ± 0.0261 | 0.4403 | 107,210 |
| t300_dNone_l1_fsqrt | 0.9943 | 0.9209 | 0.9210 ± 0.0167 | 0.3731 | 78,634 |
| t500_d20_l1_flog2 | 0.9943 | 0.9209 | 0.9209 ± 0.0189 | 0.4719 | 140,070 |

Marginal means over the grid (mean / best validation macro-F1 for each value):

| Hyperparameter | Values → mean (best) |
|---|---|
| Trees | 100 → 0.8989 (0.9193) · 300 → 0.9041 (0.9248) · 500 → 0.9054 (0.9266) |
| Max depth | 5 → 0.8948 (0.9091) · 10 → 0.9037 (0.9193) · 20 → 0.9048 (0.9209) · 30 → 0.9055 (0.9266) · None → 0.9054 (0.9248) |
| Min leaf | 1 → 0.9098 (0.9266) · 2 → 0.9057 (0.9149) · 5 → 0.9015 (0.9145) · 10 → 0.8942 (0.9058) |
| Max features | log2 → 0.9058 (0.9266) · √d → 0.9054 (0.9210) · 0.2d → 0.8973 (0.9078) |

What the grid shows:

- **Capacity helps, and averaging controls the variance.** Validation F1 rises with depth and falls with leaf size, while training F1 climbs to its 0.9943 ceiling. Fully grown trees overfit individually, but bagging 300 trees with random feature subsets keeps validation performance rising. The shallow, large-leaf forests (depth 5, leaf 10) underfit: train 0.90–0.94, validation 0.88–0.91.
- **Fewer features per split works better.** 0.2d (about 89 features) is clearly worst. Considering many features lets every tree pick the same few dominant ones (indoor facility, colour, "waka"), so the trees become correlated and averaging gains less.
- **The number of trees saturates.** Going from 100 to 300 helps; going from 300 to 500 does not reliably help.

### 6.2 Stage 1b: boundary extensions (depth None, leaf 1)

| Max features | 300 trees | 500 trees | 1000 trees |
|---|---:|---:|---:|
| 3 | 0.9177 | 0.9179 | 0.9178 |
| 5 | 0.9162 | 0.9162 | 0.9192 |
| log2 (8) | **0.9248** | 0.9235 | 0.9236 |
| 12 | 0.9120 | 0.9192 | 0.9178 |
| 16 | 0.9163 | 0.9150 | 0.9180 |
| √d (21) | 0.9210 | 0.9151 | 0.9196 |

log2 stays best at every tree count, so it is an interior optimum and the edge concern is resolved. A thousand trees bring no gain and double the size. The curves are noisy: points differ by about 0.005 while fold SDs are about 0.025. The consistency of log2 across three tree counts is the convincing evidence, more than any single number.

![Tuning curves](../random_forest/results/tuning_curves.png)

*`random_forest/results/tuning_curves.png`: train vs validation macro-F1 (mean ± fold SD) for each hyperparameter, with the others held at the selected values.*

### 6.3 Stage 2: encoder profiles with the tuned forest (t300_dNone_l1_flog2)

| Profile | Features | Val. acc. | Val. macro-F1 | Val. log loss |
|---|---:|---:|---:|---:|
| **default** | 444.4 | 0.9251 | **0.9248 ± 0.0273** | 0.4395 |
| counts | 444.4 | 0.9237 | 0.9235 ± 0.0260 | 0.4370 |
| raw price | 444.4 | 0.9237 | 0.9234 ± 0.0282 | 0.4400 |
| trim checkboxes (5%) | 441.8 | 0.9194 | 0.9190 ± 0.0243 | 0.4336 |
| TF-IDF | 444.4 | 0.9180 | 0.9178 ± 0.0279 | 0.4363 |
| compact vocab (5/75) | 277.6 | 0.9179 | 0.9178 ± 0.0270 | 0.4094 |
| bigrams | 514.0 | 0.9180 | 0.9175 ± 0.0286 | 0.4175 |
| no missing flags | 432.4 | 0.9165 | 0.9162 ± 0.0306 | 0.4337 |
| colour as text | 452.0 | 0.9166 | 0.9162 ± 0.0175 | 0.4362 |
| Likert one-hot | 456.4 | 0.9137 | 0.9133 ± 0.0250 | 0.4545 |

Stage 2b retuned the alternatives over {300, 500} trees × {log2, √d}. Best results: counts 0.9250 (500, log2), raw price 0.9235 (500, log2), no missing flags 0.9164 (500, √d). None beat the default's stage-1 best, so the default encoder stays (D11, D12). Unlike the MLP, which gained from TF-IDF, the forest is indifferent to how word features are weighted. That is expected, because a split threshold on a binary, count or TF-IDF value separates the same "word present" rows.

### 6.4 Stage 3: seed sensitivity (same folds, forest seed changed)

| Finalist | Seed 42 | Seed 7 | Seed 311 | Mean |
|---|---:|---:|---:|---:|
| **t300_dNone_l1_flog2** | 0.9248 | 0.9206 | 0.9204 | **0.9219** |
| t500_d30_l1_flog2 | 0.9266 | 0.9222 | 0.9161 | 0.9216 |
| t500_dNone_l1_flog2 | 0.9235 | 0.9193 | 0.9132 | 0.9187 |
| t300_dNone_l1_fsqrt | 0.9210 | 0.9165 | 0.9121 | 0.9165 |

The selection holds up: it has the best mean and the narrowest range. Seed 42 is optimistic for every finalist, which is the expected winner's-curse effect of choosing on seed 42. A realistic CV figure for the selected forest is therefore about **0.922** rather than 0.925.

## 7. Selected model and standardized metrics

### 7.0 Selected hyperparameters

| Parameter | Value |
|---|---|
| Config ID | `t300_dNone_l1_flog2` |
| n_estimators | 300 |
| max_depth | None (grow until pure or min leaf) |
| min_samples_leaf | 1 |
| max_features | `"log2"` → 8 features per split |
| criterion / bootstrap | gini / True |
| min_samples_split / class_weight | 2 / None |
| random_state | 42 |
| Encoder | `PreprocessingConfig()` (ordinal Likert, binary unigrams, min_df 3, max_terms 150, colour palette, log price, missing flags, scaled numerics) |
| Full-development fit | 484 features, 136,866 total nodes |

### 7.1 Standardized metrics table

| Metric | Baseline (CV) | Selected (CV, mean ± sample SD) | Selected pooled OOF | Selected frozen internal test |
|---|---:|---:|---:|---:|
| Mean CV training accuracy | 0.9943 | **0.9943 ± 0.0023** | — | — |
| Mean CV validation accuracy | 0.9180 ± 0.0219 | **0.9251 ± 0.0269** | 0.9253 (644/696) | — |
| Mean CV validation macro-F1 | 0.9178 ± 0.0217 | **0.9248 ± 0.0273** | 0.9251 | — |
| Internal test accuracy | — | — | — | **0.9023 (157/174)** |
| Internal test macro-F1 | — | — | — | **0.9022** |
| Log loss | 0.3726 ± 0.0394 | 0.4395 ± 0.0351 (training 0.1422) | 0.4395 | 0.4356 |

The baseline-to-selected gain is +0.71 pp accuracy and +0.0070 macro-F1, which is well inside one fold SD. The tuning improvement is real but modest.

**Overfitting check:** training accuracy is 0.9943 against validation 0.9251, a gap of 6.9 pp. Training sits at its ceiling because fully grown trees memorise their bootstrap samples. The 0.57% shortfall from 100% is the 7 identical blank rows. Such a gap is normal for a random forest and does not mean the model generalises badly. The tuning curves show validation F1 *rising* with capacity, so restricting depth or leaf size would cost accuracy rather than gain it.

### 7.2 Individual validation fold scores (selected, seed 42)

| Fold | Train rows | Val rows | Features | Nodes | Train acc. | Val acc. | Val macro-F1 | Val log loss |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 555 | 141 | 448 | 112,476 | 0.9928 | 0.9504 | 0.9503 | 0.4060 |
| 2 | 555 | 141 | 433 | 110,628 | 0.9982 | 0.9433 | 0.9436 | 0.4833 |
| 3 | 558 | 138 | 454 | 110,428 | 0.9928 | 0.9130 | 0.9126 | 0.4450 |
| 4 | 558 | 138 | 444 | 111,144 | 0.9928 | 0.9348 | 0.9342 | 0.4020 |
| 5 | 558 | 138 | 443 | 109,994 | 0.9946 | 0.8841 | 0.8832 | 0.4610 |

Fold 5 is the hardest for the forest; on the same folds, the MLP's two weakest folds were 2 and 5. The 6.6 pp spread between the best and worst fold is a reminder that the 174-row reserve estimate carries similar uncertainty.

### 7.3 Per-class precision, recall and F1

| Sport | OOF precision | OOF recall | OOF F1 | Test precision | Test recall | Test F1 |
|---|---:|---:|---:|---:|---:|---:|
| Baseball | 0.9083 | 0.9397 | 0.9237 | 0.8710 | 0.9310 | 0.9000 |
| Basketball | 0.9247 | 0.9526 | 0.9384 | 0.8852 | 0.9310 | 0.9076 |
| Soccer | 0.9447 | 0.8836 | 0.9131 | 0.9608 | 0.8448 | 0.8991 |

Support is 232 per class for OOF and 58 per class for the test set.

### 7.4 Confusion matrices (rows = actual, columns = predicted)

**Development OOF** (644 correct, 52 wrong):

| Actual \ Pred | Baseball | Basketball | Soccer |
|---|---:|---:|---:|
| Baseball | 218 | 6 | 8 |
| Basketball | 7 | 221 | 4 |
| Soccer | 15 | 12 | 205 |

**Frozen internal test** (157 correct, 17 wrong):

| Actual \ Pred | Baseball | Basketball | Soccer |
|---|---:|---:|---:|
| Baseball | 54 | 4 | 0 |
| Basketball | 2 | 54 | 2 |
| Soccer | 6 | 3 | 49 |

![OOF confusion matrix](../random_forest/results/confusion_matrix_oof.png)

**Common misclassifications:** Soccer is the class the forest finds hardest. It has the lowest recall in both OOF (205/232, 88.4%) and test (49/58, 84.5%), but the highest precision (0.945 and 0.961). So the forest rarely *predicts* Soccer wrongly, but it often sends true Soccer rows to Baseball (15 OOF, 6 test) or Basketball (12 OOF, 3 test). In OOF, Soccer→Baseball is the largest single error, and Baseball–Soccer confusion in both directions accounts for 23/52 errors. The likely mechanism, a hypothesis rather than a demonstrated cause, is that Soccer's strongest cues are sparse tokens such as "waka", "latin" music and "green". When a respondent omits them, the remaining profile (outdoor, summer, moderate ease) overlaps with Baseball. The MLP shows the same Soccer-recall weakness (OOF 0.888, test 0.879).

### 7.5 Feature importance (frozen model, mean decrease in impurity, top 10)

venue: indoor facility 0.043 · colour: green 0.039 · colour: orange 0.038 · song: "waka" 0.035 · season: winter 0.032 · ease 0.030 · music: latin 0.027 · colour: blue 0.026 · price 0.025 · music: hip-hop/rap 0.025.

These agree with the EDA's strongest signals. MDI is biased toward continuous features such as ease and price, so it is only descriptive.

## 8. Comparison with the MLP (common protocol)

| Metric | Random forest | MLP (from `MLP_DEVELOPMENT_LOG.md`) |
|---|---:|---:|
| CV val. accuracy | 92.51% ± 2.69 pp | 92.25% ± 1.00 pp |
| CV val. macro-F1 | 0.9248 ± 0.0273 | 0.9221 ± 0.0098 |
| Seed-averaged CV macro-F1 (42/7/311) | 0.9219 | 0.9213 |
| CV val. log loss | 0.4395 | 0.3444 |
| Internal test accuracy | 90.23% (157/174) | 90.23% (157/174) |
| Internal test macro-F1 | 0.9022 | 0.9024 |
| Internal test log loss | 0.4356 | 0.6172 |

The two families are tied on classification: the CV difference is 0.003, far below either fold SD, and both score 157/174 on the test. The MLP is more stable across folds (SD 0.010 vs 0.027) and gives better CV probabilities. The forest's probabilities held up better on the reserve (0.436 vs 0.617). Logistic regression results are still needed before the team chooses. Under the proposal's rule (best CV macro-F1, accuracy as tie-break), the forest would edge ahead, but the margin is within noise. Fold stability, the softmax result, or a forest + MLP ensemble (a proposal extension) are reasonable deciders for the team.

## 9. Single-number test estimate

If the forest is chosen: **about 90%**. The frozen reserve gave 90.23% (157/174). That sits 2.3 pp below the CV mean of 92.5% and within the CV fold range of 88.4–95.0%. The seed-averaged CV of 92.2% and the reserve result both point to about 90–92%, and the reserve is the unbiased one. The instructor test set is written by TAs and instructors rather than students, so cultural cues such as songs and colours may transfer less well. That argues for quoting the lower, reserve-based figure.

## 10. Deployment

`random_forest/train.py` refits the frozen configuration on the 696 development rows. It exports the encoder (`artifacts/rf_preprocessing.npz`) and the forest (`artifacts/rf_model.npz`), with all 300 trees flattened into one node table that uses global child indices. `random_forest/pred.py` provides `predict_all(filename)` and imports only the standard library, NumPy, pandas and the shared `preprocessing.py`. It walks every tree for every row at once and averages the leaf probabilities, as sklearn does. Thresholds and leaf probabilities are kept in float64, and inputs are cast through float32, to reproduce sklearn's internal comparison exactly.

Design decisions:
- The deployed model is the development-only fit, so the 90.23% reserve score belongs to exactly this artifact. `--scope all` refits on all 870 rows if the team prefers more data. That model has no held-out score of its own.
- Float64 leaf values are used instead of float32. They give exact probability parity, at a cost of 1.1 MB instead of 0.72 MB, which is still far below the limit.
- Prediction is vectorised across trees. A row-by-row Python loop would also meet the 1-minute rule but would be about 100× slower.

| Verification (recorded run) | Result |
|---|---|
| Probability parity vs sklearn, 696 training rows | max abs. diff 2.8e-17, 100% label agreement |
| Probability parity vs sklearn, 174 reserve rows | max abs. diff 0.0, 100% label agreement |
| Standalone run from `/`, sklearn/scipy/torch/tensorflow imports blocked | none loaded; passes |
| 60 rows, cold process including imports and loading | 0.25 s |
| Reserve via `predict_all`, label column removed, columns reordered | 157/174, the same as section 7 |
| Submission package (`pred.py`, `preprocessing.py`, 2 NPZ files) | 1,121,279 bytes |

To stage a submission folder: `python random_forest/train.py --stage /path/to/new_folder`. The root `pred.py` is still the course template. Copy the staged files in only if the team selects the forest.

## 11. Limitations and integrity notes

- All selection used the same five development folds (seed 42). That makes the CV figures for the chosen configuration slightly optimistic, as the seed check shows. With 222 evaluations, some of the best seed-42 score is selection noise.
- The reserve was scored exactly once, after `best_config.json` was frozen, and no setting changed afterwards. The shared docs note that historical split changes may have exposed some reserve respondents in earlier exploratory work.
- Fold SDs describe variability and are not confidence intervals. No claim is made that the forest is statistically better than the MLP.
- The log loss uses sklearn's probability clipping, because unanimous wrong votes give probability 0.
- The sample is small (232 development respondents) and drawn only from students, while the official test population differs.

## 12. Reproduction

From the repository root, with the shared environment:

```bash
cd random_forest
python tune.py baseline
python tune.py grid
python tune.py extend "$(python -c 'import json;print(json.dumps([dict(n_estimators=t,max_depth=None,min_samples_leaf=1,max_features=f) for t in (300,500,1000) for f in (3,5,12,16)]+[dict(n_estimators=1000,max_depth=None,min_samples_leaf=1,max_features=f) for f in ("log2","sqrt")]))')"
python tune.py profiles '{"n_estimators":300,"max_depth":null,"min_samples_leaf":1,"max_features":"log2"}'
python tune.py retune
python tune.py seeds '[["default",{"n_estimators":300,"max_depth":null,"min_samples_leaf":1,"max_features":"log2"}],["default",{"n_estimators":500,"max_depth":30,"min_samples_leaf":1,"max_features":"log2"}],["default",{"n_estimators":500,"max_depth":null,"min_samples_leaf":1,"max_features":"log2"}],["default",{"n_estimators":300,"max_depth":null,"min_samples_leaf":1,"max_features":"sqrt"}]]'
python evaluate.py oof
python evaluate.py test     # scores the reserve; run once only
python figures.py
```

Results append to `results/cv_results.csv`, so delete it before a full rerun. The total compute was about 15 minutes on 2 CPU cores.

## 13. AI disclosure

Claude (Anthropic) read the README, `PREPROCESSING.md`, the proposal and the course instructions. It wrote the `random_forest/` code, ran all experiments, chose settings using the rules above, produced the figures, and drafted this log from the recorded result files. The student should confirm and take responsibility for these decisions before they go into the report.
