# CSC311 — Final model selection decision log

**Purpose:** Handover to the report writer and submission coordinator. This is an evidence record, not the final report. It supersedes earlier handover references to softmax regression as an outstanding model. The three completed families are Complement Naive Bayes (NB), random forest (RF), and multilayer perceptron (MLP).

**Decision:** Recommend the frozen Complement NB model with smoothing `alpha=0.3`, fitted on all 696 canonical development rows. The team should confirm the decision before submission. Do not tune the model again. This choice prioritizes simplicity and comparable development performance; it is not a claim that NB is statistically superior.

## 1. Sources and independent audit

The audit inspected the GitHub repository `vigneshkhajuria/csc311-project-`, with RF on `main` (also on `ethan`), NB on `naive-bayes`, and MLP on `feature/neural-network`. It checked the actual code and aggregate records, not just developer messages. The following evidence is available to the report writer:

- [Shared EDA/preprocessing handover](https://github.com/vigneshkhajuria/csc311-project-/blob/main/docs/EDA_AND_PREPROCESSING_LOG.md), [shared preprocessing decisions](https://github.com/vigneshkhajuria/csc311-project-/blob/main/docs/PREPROCESSING_DECISIONS.md), [API](https://github.com/vigneshkhajuria/csc311-project-/blob/main/PREPROCESSING.md).
- NB: [development log](https://github.com/vigneshkhajuria/csc311-project-/blob/naive-bayes/docs/NAIVE_BAYES.md), [search](https://github.com/vigneshkhajuria/csc311-project-/blob/naive-bayes/nb_tune.py), [final training/export](https://github.com/vigneshkhajuria/csc311-project-/blob/naive-bayes/nb_final.py), [reserve evaluation](https://github.com/vigneshkhajuria/csc311-project-/blob/naive-bayes/nb_internal_eval.py), [CV results](https://github.com/vigneshkhajuria/csc311-project-/blob/naive-bayes/results/naive_bayes/final_stats.json), [test results](https://github.com/vigneshkhajuria/csc311-project-/blob/naive-bayes/results/naive_bayes/internal_eval.json), [all trials](https://github.com/vigneshkhajuria/csc311-project-/blob/naive-bayes/results/naive_bayes/all_trials.csv).
- RF: [development log](https://github.com/vigneshkhajuria/csc311-project-/blob/main/docs/RANDOM_FOREST_DEVELOPMENT_LOG.md), [fold harness](https://github.com/vigneshkhajuria/csc311-project-/blob/main/random_forest/common.py), [search](https://github.com/vigneshkhajuria/csc311-project-/blob/main/random_forest/tune.py), [evaluation](https://github.com/vigneshkhajuria/csc311-project-/blob/main/random_forest/evaluate.py), [final training/export](https://github.com/vigneshkhajuria/csc311-project-/blob/main/random_forest/train.py), [CV results](https://github.com/vigneshkhajuria/csc311-project-/blob/main/random_forest/results/evaluation.json), [test results](https://github.com/vigneshkhajuria/csc311-project-/blob/main/random_forest/results/test_results.json), [fold-level trial CSV](https://github.com/vigneshkhajuria/csc311-project-/blob/main/random_forest/results/cv_results.csv).
- MLP: [development log](https://github.com/vigneshkhajuria/csc311-project-/blob/main/docs/MLP_DEVELOPMENT_LOG.md), [training](https://github.com/vigneshkhajuria/csc311-project-/blob/feature/neural-network/neural_network/train.py), [tuning](https://github.com/vigneshkhajuria/csc311-project-/blob/feature/neural-network/neural_network/tune.py), [findings](https://github.com/vigneshkhajuria/csc311-project-/blob/feature/neural-network/neural_network/results/FINDINGS.md), [CV results](https://github.com/vigneshkhajuria/csc311-project-/blob/feature/neural-network/neural_network/results/evaluation.json), [test results](https://github.com/vigneshkhajuria/csc311-project-/blob/feature/neural-network/neural_network/results/test_results.json).
- Course documents: `CSC311_Project_Instructions.pdf` §§3.4–3.5 and Table 4, `CSC311_Project_Report_Template_202609_Solutions.pdf` Methodology, Results, Appendix B §5(b), and original `proposal.pdf` Planned Methodology (Validation, Evaluation metrics, Final model and test estimate).

### 1.1 Comparability

The dataset and both shared modules had identical Git blob hashes on all three branches:

| File | Git blob hash |
|---|---|
| `data/csc311_project_training_202609.csv` | `1e11be986aa57ee599faed2d576d7fd0a26af819` |
| `data_split.py` | `5d21866f4a98338683729ea7d8cd1d5fda90ff8d` |
| `preprocessing.py` | `78d0b8db93945096eff45da9c00f721f8857d988` |

The attached original CSV also matched the repository dataset hash. Each family uses the same seed-42 respondent split: 696 development rows / 232 respondents, 174 reserved rows / 58 respondents; one row per sport per respondent, classes balanced. The five GroupKFold folds contain 555/141, 555/141, 558/138, 558/138 and 558/138 training/validation rows. No respondent crosses a fold boundary. Each encoder learns its vocabulary, median, scaling and other fitted quantities only from its fold's training rows. IDs and labels are excluded from predictors. Different chosen encoding profiles are legitimate tuned parts of the model families, not inconsistent partitions.

### 1.2 Implementation findings

| Family | Evidence reviewed | Assessment |
|---|---|---|
| Complement NB | `nb_tune.py`, `nb_final.py`, `nb_internal_eval.py`, `nb_predict.py`, best-variant JSON and trial records | Fold isolation is correctly implemented. Multinomial/Complement require nonnegative inputs, and the selected profile disables centering/scaling. Four variants and smoothing settings were explored; Complement led on the primary metric. Export's multiclass scoring is `X @ feature_log_prob_.T`, followed by stable softmax; no class prior is added for multiclass Complement NB, matching sklearn's logic. No blocking flaw identified. |
| RF | `common.py`, `tune.py`, `evaluate.py`, `train.py`, `pred.py`, fold CSV and selected configuration | Correct fold-local encoder, fresh forest per fold, Gini/bootstrap, class probabilities and aggregate metrics. Re-aggregation of 1,110 recorded fold fits confirmed the selected candidate. Export uses global child indices and averages normalized leaf values; float32 feature conversion matches sklearn tree traversal. No blocking flaw identified. |
| MLP | Previously audited train/tune/evaluate/export/inference/test code, CV and reserve JSON | Correct fold-local encoder, fixed budgets and multiclass class order. Selected configuration and metrics are supported by records. No blocking flaw identified. |

The RF search logged 222 evaluations (including repeat/profile/seed evaluations), and the MLP logged 29 distinct configurations plus extra-seed runs (165 fold fits during tuning). NB's 720 recorded configuration-and-smoothing trials include repeated greedy-search evaluations, not necessarily 720 unique configurations. All three models were tuned before family comparison; the search strategies and budgets differ, so the comparison is not an exactly equal-compute experiment. No complete tuning search was rerun during this audit.

Minor issues: NB uses explicit 1e-6 probability flooring and renormalization for reported log loss, while RF/MLP use sklearn's default calculation. NB's greedy preprocessing comparisons are sequential, not necessarily isolated effects versus the same baseline. Its parity claim is documented but not covered by a committed comprehensive standalone test suite. The RF log contains stale references to softmax and an outdated artifact size; its actual metadata lists a 1,100,203-byte forest archive and 2,374-byte encoder archive, and the reported staged package is 1,121,279 bytes. No implementation changes are necessary for classification comparison.

### 1.3 Independent replay of frozen configurations

An independently reconstructed encoder matching the selected source transformations was used to train each of the three frozen configurations on the original CSV's five development folds (15 fits total). The replay ran with sklearn 1.8.0, NumPy 2.3.5 and pandas 2.2.3, not necessarily the developers' exact environments. All 15 fold-level training accuracies, validation accuracies and validation macro-F1 values reproduced the saved values (NB's recorded fold values are rounded). This is an independent cross-check of the reported classification results, not a rerun of the full searches or a test of the committed NPZ files. The replay never scored reserved observations. The separate `model_selection_audit.py` is an audit-only reconstruction, not the production encoder; its output is aggregate only.

Using the same unmodified sklearn `log_loss` call for all three in this replay gave mean CV log losses NB 0.2436898763, RF 0.4394621550, MLP 0.3444225674. NB's reported clipped CV value (0.2436898985) is practically identical for this dataset. The test log losses retain their original conventions; no additional reserve evaluation was run.

## 2. Decision policy and evidence

The original proposal planned selection by best mean grouped-CV macro-F1 with accuracy as a tie-break, and separately states that if models are close (approximately within one SD), prefer the simpler one and compare folds. The instructor's guiding solutions likewise recommend fold-by-fold comparison, other metrics, repeated splits and simplicity if models remain close. Neither source equates overlapping fold SDs with statistical equivalence.

For this team-level decision we operationalize closeness as an absolute macro-F1 difference of at most **0.003** from the largest mean, a practical margin already used within RF and MLP selection. This team-level numeric threshold is a decision adopted now, not a rule pre-registered before seeing the results. Apply mean validation macro-F1 first, then prefer a defensibly simpler model within the margin, with validation accuracy, fold variability and training–validation gap as corroborating evidence. Do not use reserve metrics to rank the candidates. Because all reserve results were already disclosed, we cannot claim that the family selection was blinded to them; the choice is justified on development evidence instead.

### 2.1 Standardized comparison (mean across five folds, sample SD)

| Metric | Complement NB | Random forest | MLP |
|---|---:|---:|---:|
| Training accuracy | 0.94719 ± 0.00701 | 0.99426 ± 0.00234 | 0.99426 ± 0.00234 |
| Validation accuracy | 0.92239 ± 0.01384 | **0.92510 ± 0.02689** | 0.92248 ± 0.00997 |
| Validation macro-F1 | 0.92263 ± 0.01372 | **0.92481 ± 0.02725** | 0.92214 ± 0.00981 |
| Training–validation accuracy gap (percentage points) | 2.48 | 6.92 | 7.18 |
| Validation log loss (recorded) | 0.24369 | 0.43946 | 0.34442 |
| Reserved test accuracy | 0.91379 (159/174) | 0.90230 (157/174) | 0.90230 (157/174) |
| Reserved test macro-F1 | 0.91459 | 0.90222 | 0.90242 |
| Reserved test log loss (recorded) | 0.29103 | 0.43557 | 0.61721 |

Accuracy is the course's prediction metric and all classes are balanced. Macro-F1 averages class F1 equally and guards against overlooking a weak class. Log loss penalizes poorly assigned probabilities (especially confident errors), and per-class precision/recall and confusion matrices expose class-specific errors. Fold SDs describe variability, not confidence intervals or a significance test. The same folds guided model tuning; estimates may therefore be optimistic. The reserve results are descriptive checks after individual configurations were frozen.

### 2.2 Paired development folds

| Fold | NB accuracy | RF accuracy | MLP accuracy | NB macro-F1 | RF macro-F1 | MLP macro-F1 |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 0.9433 | 0.9504 | 0.9220 | 0.94323 | 0.95033 | 0.92199 |
| 2 | 0.9078 | 0.9433 | 0.9078 | 0.90851 | 0.94362 | 0.90757 |
| 3 | 0.9130 | 0.9130 | 0.9275 | 0.91252 | 0.91262 | 0.92736 |
| 4 | 0.9275 | 0.9348 | 0.9348 | 0.92765 | 0.93424 | 0.93397 |
| 5 | 0.9203 | 0.8841 | 0.9203 | 0.92125 | 0.88324 | 0.91979 |

RF is ahead of NB in four of five folds, but the third fold is almost identical and NB beats RF appreciably on fold 5. NB beats MLP on three of five macro-F1 comparisons. MLP has the lowest fold SD, NB is intermediate, and RF the highest. A strict maximum-mean-macro-F1 rule would select RF; the near-tie criterion is necessary to justify choosing NB. RF's macro-F1 lead over NB is 0.00217825 (0.218 percentage points), and over MLP 0.00267219 (0.267 points). NB's CV accuracy is only 0.271 percentage points below RF. These are small practical differences, not proof that the true accuracies are equal.

### 2.3 Reasons for selecting Complement NB

- All three are within the 0.003 practical margin of the best mean development macro-F1. NB gives up only a small amount of mean development accuracy/F1 relative to RF.
- NB's class scoring is additive in features. Compared with a forest of 300 trees (136,866 nodes in its development fit) and an MLP with 70,531 parameters, the three-class NB scoring model is compact and easier to inspect. Its nonnegative weighted features are well suited to the many word and survey indicators found in EDA. This does not imply that numeric and text features are literally independent or that the probability model is calibrated.
- NB has the smallest training–validation accuracy gap, less fold variability than RF, and much better development log loss (confirmed under the same log-loss convention in the replay). Lower gap is evidence of less observed overfitting, not a guarantee against distribution shift. MLP is the most stable by fold SD, which is a genuine advantage but does not outweigh the simplicity trade-off here.
- NB's developer checked three other shuffled grouped partitions with the fixed selected settings: validation accuracies 0.90937, 0.91237 and 0.90792 (mean 0.90989); corresponding macro-F1 values 0.90915, 0.91235 and 0.90786. These reuse the development respondents, so they are not independent external tests. The RF/MLP seed checks instead change model initialization/bootstrap seeds on the original folds; these different robustness experiments are not directly comparable.
- Deployment of NB requires only additive scoring and preprocessing, with 19,967 bytes of existing NPZ parameters/encoder combined. All three models are within the course size/runtime constraints, so size is a convenience rather than a grading advantage.

Do not say that NB obtained the highest mean validation accuracy or that its test advantage proves superiority. The reserve advantage is two correct predictions and the instructor distribution may differ. Do not introduce an ensemble, change alpha, or modify preprocessing after inspecting the reserve.

## 3. Selected configuration

| Setting | Value |
|---|---|
| Model | `sklearn.naive_bayes.ComplementNB` |
| Smoothing | `alpha=0.3` |
| Other estimator settings | sklearn defaults, including `norm=False` |
| Training scope for selected artifacts | 696 canonical development rows |
| Class order | Baseball, Basketball, Soccer |
| Encoder | `PreprocessingConfig(text_weight="tfidf", min_df=2, max_terms=300, scale_numeric=False)` |
| Other encoder options | ordinal Likert, unigram words, fixed colour palette, `log1p` price, missing indicators retained, all observed checkbox options, no song character n-grams |
| Numeric feature treatment | Median imputation without standardization, preserving nonnegative features |
| Text representation | Smoothed IDF, term counts weighted and L2-normalized separately per field; fold-fitted vocabulary |

Complement NB estimates smoothed feature frequencies from the complement of each class. For class c, with complement feature mass N_ci and smoothing alpha, the normalized complement frequency is `(N_ci + alpha) / (sum_j N_cj + alpha*d)`. With sklearn's default `norm=False`, the score weights are negative log complement frequencies. For encoded row x, compute `s_c = sum_i x_i*w_ci` and choose the class with the highest score. Softmax can normalize these scores for the reported probability metrics. No iterative optimizer is required; the smoothing controls sensitivity to rare features. The other variants were tuned and considered in the NB log; use the actual Complement variant name, not Multinomial as a substitute.

For Methodology comparison, the final RF is 300 trees, unlimited depth, leaf size 1, log2(d) features per split, bootstrap and Gini, seed 42, default encoder. The final MLP is hidden widths (128, 64), ReLU/softmax, Adam, learning rate 0.001, alpha 0.001, batch size 64, 300 fixed epochs, seed 42, shared TF-IDF profile with the default vocabulary thresholds and scaling retained. Detailed tuning ranges and baseline-to-final results are in their respective development logs.

## 4. Final model error analysis and projected accuracy

Selected NB's reserved confusion matrix (rows actual, columns predicted):

| Actual / predicted | Baseball | Basketball | Soccer |
|---|---:|---:|---:|
| Baseball | 53 | 5 | 0 |
| Basketball | 4 | 54 | 0 |
| Soccer | 4 | 2 | 52 |

| Sport | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Baseball | 0.8689 | 0.9138 | 0.8908 | 58 |
| Basketball | 0.8852 | 0.9310 | 0.9076 | 58 |
| Soccer | 1.0000 | 0.8966 | 0.9455 | 58 |

159 correct / 174, 15 errors. Baseball–Basketball confusion accounts for nine errors; six true Soccer rows are classified as another sport. Soccer has perfect observed precision on this small reserve but lowest recall, and Baseball has the lowest F1. Sparse or missing distinctive cultural/textual cues are plausible explanations, not established causes. Do not interpret 100% precision on 52 Soccer predictions as a guarantee for new data.

Development pooled out-of-fold NB confusion: `[[217,7,8],[10,218,4],[16,9,207]]` (232 actual rows per class); Soccer has the lowest OOF recall, consistent with the reserve. See `docs/NAIVE_BAYES.md` and `results/naive_bayes/figs/confusion.png` for the OOF matrix and other figures. Label any confusion matrix explicitly as OOF or reserve.

**Single-number estimate of official unseen accuracy: 91%.** Justification: the frozen NB reserve accuracy is 91.38%, its original mean CV accuracy is 92.24%, and mean accuracy on three other grouped development partitions is approximately 90.99%. The latter supports a conservative 91% point estimate, but all these measurements derive from the same released student dataset. The internal reserve was excluded from the new shared EDA, tuning and training before the individual frozen evaluations, but earlier project splits potentially exposed some of these observations; additionally all three reserve scores were visible before family selection. The internal reserve is therefore not a pristine independent test of the full selection process. Official TA/instructor responses remain unseen and may differ culturally or in vocabulary, so 91% is a projection, not a measured official score or guarantee.

## 5. Submission and report handover

Keep the already evaluated development-only NB fit for the initial final submission (no full-data refit by default). This preserves the connection between the evaluation and model. Refitting on all 870 released rows could be a separate team-authorized decision, but the refitted model would have no reserve evaluation of its own; do not claim the old test result belongs to new parameters. No additional tuning is needed.

The selected inference package should contain the exact committed `results/naive_bayes/export/nb_predict.py` renamed `pred.py`, the matching `survey_params.npz`, `nb_params.npz`, and the common `preprocessing.py`, at the same directory level. Verify actual original artifacts against a fresh fit of the exact selected config using **development-only** rows, plus synthetic input cases. Test stand-alone `predict_all` from another working directory, row order and exact class labels, missing label column, unseen tokens, blank/header-only inputs, allowed imports, no networking, and total package <=10 MB / about 60 rows within one minute. Do not score reserve again or alter model selection. The NB log reports parity to 1e-14; the audit has not independently loaded the exact committed NPZ files yet. Stage and verify before submitting.

For the report assignment, `code.zip` must include all `.py`/`.ipynb` used to develop the final model and exclude `data/`. Include shared EDA, preprocessing, all three model-family training/tuning/evaluation/export code, relevant tests, and original baseline used in development. Preserve paths, exclude raw data, virtual environments, caches, .git, generated binary weights and output files unless explicitly needed; optional inclusion of this audit script documents selection. The report and prediction are separate submissions. For the prediction assignment submit `pred.py` and required supporting files, not `code.zip` as a replacement.

Report writer: use the EDA log for Data Exploration (max 2 pages), three model logs for Methodology (max 3 pages), and the comparison table/selection reasoning and selected NB error matrix above for Results (max 1 page). The Executive Summary (max 1/4 page) should identify NB as the selected model, RF as the raw CV leader, and projected accuracy 91%. Each contributor supplies their own short contribution/learning statement (max three sentences each). Confirm actual NB AI assistance and software environment with its developer, and credit both AI implementation assistance and this ChatGPT review/replay/decision-log work accurately. The original proposal planned softmax regression among the three main families; final implementation substituted NB, originally proposed as an extra baseline. State this deviation openly. The final report should not claim that softmax is a tuned fourth family.

**Outstanding actions:** Team confirmation of near-tie NB decision, final integration of outstanding branches, deployment parity and standalone compliance test of the actual NB artifacts, code.zip manifest check, final report integration and submission. This log does not claim that any Git merge, push, or final package generation has been performed.
