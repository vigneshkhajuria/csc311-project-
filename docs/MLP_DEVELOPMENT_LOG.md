# CSC311 — Multilayer perceptron development and evaluation log

**Purpose:** Complete evidence handover to the final report writer. This log documents the MLP work package, including actual experimental results, the reasoning behind decisions, deployment and the frozen internal test result. It is not the final report. The companion `EDA_AND_PREPROCESSING_LOG.md` describes the shared EDA, split and encoder.

**Source:** [MLP branch](https://github.com/vigneshkhajuria/csc311-project-/tree/feature/neural-network/neural_network), including the original [training/tuning commit 8d0824a](https://github.com/vigneshkhajuria/csc311-project-/commit/8d0824aa171803033e420026827eaf272dc8f414), the deployment implementation and the reserved-test aggregate JSON. All measurements below are from the existing recorded experiments; no new model fitting or test scoring was performed to compile this log.

## 1. Executive handover summary

The MLP was chosen as a nonlinear model family alongside the group's softmax regression and random forest. Survey responses provide heterogeneous numeric, categorical and text signals, and the MLP can learn interactions between them. We used the shared respondent-level seed-42 split, five-fold grouped CV and fold-fitted encoders. The initial 64-unit ReLU model achieved 90.52% mean validation accuracy. A staged search evaluated 29 unique configurations at seed 42 (145 fold fits), plus 20 seed-sensitivity fits for two finalists, for 165 tuning-stage fits. The selected network has two hidden layers of 128 and 64 units, TF-IDF encoding for the three word-based text fields, Adam, learning rate 0.001, batch size 64, L2 alpha 0.001 and 300 epochs. It achieved 92.25% ± 1.00 percentage points validation accuracy and 0.9221 ± 0.0098 macro-F1. After refitting the exact configuration on all 696 development rows and freezing the paired encoder/network, the model correctly predicted 157/174 reserve rows (90.23% accuracy, 0.9024 macro-F1). This provides an empirical generalization estimate, but the instructor test remains unseen and prior project split changes may have exposed part of the internal reserve.

**No team-wide winner is declared here.** The report writer must compare the actual tuned logistic and forest results to the MLP using the common CV metrics, and describe the model actually submitted. If the MLP wins, 90.23% is a defensible single-number projected accuracy for the official unseen data, subject to the stated limitations (not a known official test score or a guaranteed outcome).

## 2. Chronological development record

| Stage | Action | Reason / decision |
|---|---|---|
| 1. Shared pipeline integration | Reused `data_split.py`, `SurveyPreprocessor` and the five development folds. | Prevented respondent leakage and duplicate feature-engineering code. |
| 2. Baseline | Trained one 64-unit ReLU hidden layer, default binary word encoding, Adam and L2. | Established a reproducible reference before increasing complexity. |
| 3. Architecture sweep | Tested five single-layer widths and two two-layer architectures. | Small dataset relative to input dimension; compare capacity and generalization. The two leading architectures were 128×64 and 256. |
| 4. Regularization and learning rate | Compared five alpha values and three rates for the two leaders. | Investigated the training/validation gap and optimization. Alpha and rate 0.001 led both on macro-F1. |
| 5. Duration | Compared 50–500 epochs at the best resulting default-profile setting. | Assessed under/overfitting and whether prolonged training helped classification. |
| 6. Preprocessing and interactions | Compared default, compact vocabulary, bigrams and TF-IDF; checked TF-IDF with alternate architecture, L2 and shorter duration. | Shared default was chosen using other model families; MLP-specific evidence justified TF-IDF. |
| 7. Selection and seed checks | Applied predefined near-tie rule; repeated two finalists at seeds 7 and 311. | Selected 128×64, 300 epochs: high macro-F1, fewer parameters than 256, lower seed-42 fold SD than the 100-epoch variant. |
| 8. OOF evaluation | Refit selected model independently in each development fold; collect held-out probabilities. | Measure class-level errors and compare training/validation results. |
| 9. Deployment | Refit on all 696 development rows with exact selected encoder; export weights, biases and encoder. Implement NumPy forward pass and standalone `predict_all`. | Meet prediction-time import/size/runtime restrictions; preserve fitted model behavior. |
| 10. Frozen reserve evaluation | Load existing artifacts, score 174 reserve rows with NumPy inference. No retraining, tuning or artifact changes. | Measure internal generalization only after selection and freeze. |

## 3. Model justification and mathematical formulation

EDA showed class-dependent venue/season combinations, colour and food associations, song vocabulary, ordinal ratings and ticket-price distributions. For example, winter and indoor selection strongly identify Basketball, while ease and injury scores and food/song tokens help distinguish Baseball and Soccer. A linear classifier combines these signals additively; an MLP with nonlinear hidden activations can additionally learn interactions (e.g. venue and season combined with a textual cue). This is a motivation, not proof that particular interactions were learned or that the MLP is better than the tuned alternatives.

For an encoded input row `x`, use row-vector notation. With `h0 = x`, each hidden layer computes `h_l = ReLU(h_(l-1) W_l + b_l)`, where `ReLU(z) = max(0,z)` elementwise. The final affine layer gives three logits `z = h_L W_(L+1) + b_(L+1)`. Softmax probabilities are `p_k = exp(z_k) / sum_j exp(z_j)`; inference subtracts the row maximum for numerical stability. Class order is Baseball, Basketball, Soccer; the maximum-probability class is returned independently for each row. Respondent ID is a grouping key only and no cross-row label constraint is imposed.

Training uses multiclass cross-entropy plus an L2 penalty on weights (not biases). In the minibatch formulation recorded in the development findings, for batch size m:

```
L = -(1/m) sum_i log(p[i, y_i]) + alpha/(2m) sum_l ||W_l||_F^2
```

Backpropagation computes gradients through the softmax/cross-entropy and ReLU layers. Adam updates weights using running first and second gradient moments. No external pretrained network or embeddings were used. The scikit-learn `MLPClassifier` provides initialization, optimizer and training; the project's custom code controls the folds, encoder, tuning, metrics and export. For hidden widths `d1,...,dL` and input width `d0`, the trainable parameter count is `sum_l (d_(l-1)+1)*d_l`, including all biases and three outputs.

## 4. Training and validation protocol

- Canonical seed-42 80/20 respondent-level split: 696 development rows (232 respondents), 174 reserve rows (58 respondents). Each class is equally represented. Five-fold GroupKFold on development data; train/validation respondents never overlap.
- For each fold and preprocessing profile, fit a fresh encoder only on the training fold; transform the training and validation rows with the same fitted encoder. Cache those matrices only for identical profile and fold. Never fit a vocabulary/scaler on combined validation data. Retain all rows, including entirely blank responses.
- Use seed 42 for all primary model comparisons (same folds and seed). Additional seeds 7 and 311 change initialization and minibatch shuffling, not the validation groups. Training used one BLAS thread.
- Fixed activation ReLU, multiclass softmax output, solver Adam, batch size 64. No learning-rate schedule was explicitly configured; the reported `learning_rate_init` is Adam's initial rate. No dropout or validation-based early stopping was used.
- `early_stopping=False` because scikit-learn's built-in internal validation split is not respondent-group-aware. `tol=0.0` and `n_iter_no_change=epochs` place training-loss stagnation termination beyond the fixed budget; the requested epoch budgets were compared on grouped validation. All 165 tuning-stage fits reached their requested limit and emitted a maximum-iteration convergence warning. This does not establish mathematical convergence and does not justify blindly increasing epochs.
- Primary selection: mean validation macro-F1. For configurations within 0.003 of the maximum, prefer fewer mean trainable parameters, lower sample SD of validation macro-F1, then higher validation accuracy, higher mean macro-F1, then configuration ID. The extra seed fits are robustness checks rather than a new selection procedure.
- Report CV sample standard deviations as fold variability, not confidence intervals. Selection and evaluation reused the development folds; pooled OOF and CV metrics may be optimistic. The reserve was not scored until the candidate was frozen. Earlier EDA used different splits, so historical exposure remains a limitation.

## 5. Baseline and staged hyperparameter search

Baseline: `(64,)`, default binary unigram profile, ReLU, Adam, learning rate 0.001, alpha 0.001, batch size 64, 300 epochs, seed 42. Mean validation accuracy **0.9052 ± 0.0187**, macro-F1 **0.9051 ± 0.0185**, log loss **0.3458 ± 0.1164**; mean training accuracy 0.9943. Mean width 444.4 encoded features, 28,700.6 parameters. High training accuracy was already present, motivating explicit regularization and capacity comparisons.

The search reused duplicate configurations rather than training a full Cartesian product. The following tables reproduce the principal measured comparisons from `results/FINDINGS.md`. Values are validation means, with sample SD where shown (seed 42), unless otherwise stated. They are controlled comparisons: do not interpret e.g. the default-profile regularization sweep as a full sweep under TF-IDF.

### 5.1 Architecture sweep

Hold default preprocessing, alpha=0.001, learning rate=0.001 and 300 epochs fixed.

| Hidden sizes | Macro-F1 | Log loss |
|---|---:|---:|
| 16 | 0.8995 ± 0.0236 | 0.3421 ± 0.1117 |
| 32 | 0.9052 ± 0.0195 | 0.3288 ± 0.0949 |
| 64 | 0.9051 ± 0.0185 | 0.3458 ± 0.1164 |
| 128 | 0.9020 ± 0.0122 | 0.3411 ± 0.0920 |
| 256 | 0.9122 ± 0.0187 | 0.3153 ± 0.0715 |
| 64×32 | 0.9065 ± 0.0174 | 0.4101 ± 0.1025 |
| 128×64 | 0.9137 ± 0.0185 | 0.3687 ± 0.1017 |

All architectures reached mean training macro-F1 0.9943 to four decimals. Validation did not improve monotonically with width. The two leaders, 128×64 and 256, advanced. Parameter counts and small sample size justify avoiding a much deeper network.

### 5.2 L2 regularization

Hold default preprocessing, learning rate=0.001, 300 epochs. Compare a logarithmically spaced range spanning five logarithmically spaced values (1e-5 to 1e-1).

| Alpha | 128×64 macro-F1 | 128×64 log loss | 256 macro-F1 | 256 log loss |
|---|---:|---:|---:|---:|
| 0.00001 | 0.9092 ± 0.0221 | 0.4137 ± 0.1253 | 0.9067 ± 0.0219 | 0.3529 ± 0.1031 |
| 0.0001 | 0.9064 ± 0.0261 | 0.4024 ± 0.1162 | 0.9080 ± 0.0186 | 0.3470 ± 0.0941 |
| 0.001 | 0.9137 ± 0.0185 | 0.3687 ± 0.1017 | 0.9122 ± 0.0187 | 0.3153 ± 0.0715 |
| 0.01 | 0.9108 ± 0.0179 | 0.3114 ± 0.0619 | 0.9078 ± 0.0209 | 0.2792 ± 0.0599 |
| 0.1 | 0.9078 ± 0.0220 | 0.2584 ± 0.0479 | 0.9121 ± 0.0141 | 0.2371 ± 0.0508 |

Alpha 0.001 led both on mean macro-F1, so no boundary expansion was required for that primary metric. Stronger regularization improved probability quality (e.g. 256-unit alpha 0.1 log loss 0.2371) at similar or lower classification F1. This is a real trade-off rather than an unqualified improvement. The combined TF-IDF stage also tested alpha 0.1.

### 5.3 Learning rate

Hold default preprocessing, alpha=0.001 and 300 epochs. Compare rates 0.0001, 0.001, 0.01 to check optimization speed and stability.

| Initial rate | 128×64 macro-F1 | 128×64 log loss | 256 macro-F1 | 256 log loss |
|---|---:|---:|---:|---:|
| 0.0001 | 0.9108 ± 0.0216 | 0.2615 ± 0.0734 | 0.9093 ± 0.0229 | 0.2241 ± 0.0550 |
| 0.001 | 0.9137 ± 0.0185 | 0.3687 ± 0.1017 | 0.9122 ± 0.0187 | 0.3153 ± 0.0715 |
| 0.01 | 0.9079 ± 0.0267 | 0.4172 ± 0.0934 | 0.9066 ± 0.0307 | 0.4233 ± 0.1114 |

Rate 0.001 led both on macro-F1. The lower rate gave lower log loss but slightly weaker classification; the higher rate had worse macro-F1, higher variability and worse probability quality. The 128×64 setting advanced.

### 5.4 Training duration

Hold 128×64, default preprocessing, alpha=0.001 and rate=0.001.

| Epochs | Training macro-F1 | Validation macro-F1 | Validation log loss |
|---|---:|---:|---:|
| 50 | 0.9943 ± 0.0023 | 0.9091 ± 0.0246 | 0.2870 ± 0.0871 |
| 100 | 0.9943 ± 0.0023 | 0.9079 ± 0.0185 | 0.3277 ± 0.0962 |
| 200 | 0.9943 ± 0.0023 | 0.9036 ± 0.0199 | 0.3577 ± 0.1058 |
| 300 | 0.9943 ± 0.0023 | 0.9137 ± 0.0185 | 0.3687 ± 0.1017 |
| 500 | 0.9943 ± 0.0023 | 0.9065 ± 0.0180 | 0.3798 ± 0.0940 |

Training classification performance was already near-perfect at 50 epochs. Validation log loss rose while training log loss fell; this is consistent with growing confidence without reliable classification improvement. 300 epochs led this macro-F1 sweep but not log loss. The chosen model is a fixed-budget model, not a validation early-stopped one.

### 5.5 MLP-specific preprocessing comparison

Hold 128×64, alpha=0.001, rate=0.001 and 300 epochs. The preprocessing comparison was necessary because the shared default had been selected using logistic and forest references, not the MLP.

| Profile | Changes from shared default | Validation macro-F1 | Validation log loss |
|---|---|---:|---:|
| Default | Binary unigrams, min_df=3, max_terms=150 | 0.9137 ± 0.0185 | 0.3687 ± 0.1017 |
| Compact | min_df=5, max_terms=75 | 0.9096 ± 0.0212 | 0.4044 ± 0.1318 |
| Bigrams | Add adjacent word bigrams | 0.9094 ± 0.0189 | 0.3412 ± 0.1388 |
| TF-IDF | Term count × smoothed training IDF, L2-normalize each word-text field per row | 0.9221 ± 0.0098 | 0.3444 ± 0.0837 |

TF-IDF improved macro-F1 by 0.0084 versus default and reduced fold SD. It emphasizes terms specific to a document relative to commonly occurring terms and normalizes different response lengths. The observed performance difference, not an assumption that TF-IDF is always better, drove the choice. The fixed palette, checkbox, numeric and missingness features remained unchanged. Compact and bigram profiles were not retained. The combined stage tested TF-IDF with the alternate 256 architecture, stronger L2 (0.1) and 100 epochs; duplicate settings were reused.

### 5.6 Leading configurations and final choice

| Hidden sizes | Encoding | Alpha | Epochs | Accuracy | Macro-F1 |
|---|---|---:|---:|---:|---:|
| 128×64 | TF-IDF | 0.001 | 300 | 0.9225 ± 0.0100 | 0.9221 ± 0.0098 |
| 128×64 | TF-IDF | 0.001 | 100 | 0.9210 ± 0.0151 | 0.9209 ± 0.0149 |
| 256 | TF-IDF | 0.001 | 300 | 0.9210 ± 0.0166 | 0.9206 ± 0.0168 |
| 128×64 | TF-IDF | 0.1 | 300 | 0.9152 ± 0.0200 | 0.9148 ± 0.0202 |
| 128×64 | Default | 0.001 | 300 | 0.9138 ± 0.0187 | 0.9137 ± 0.0185 |

All listed rates 0.001. The 128×64 candidates have ~65,462 mean parameters, versus ~114,793 for the 256-unit alternative. Both 128×64 candidates fall within the near-tie margin and have identical parameter counts; the 300-epoch model has smaller seed-42 fold SD. The 100-epoch alternative has better mean log loss (0.3066 vs 0.3444) and nearly identical classification; neither is established as statistically superior.

| Finalist | Seed 42 | Seed 7 | Seed 311 |
|---|---:|---:|---:|
| 128×64 TF-IDF, 300 epochs | 0.9221 | 0.9194 | 0.9224 |
| 128×64 TF-IDF, 100 epochs | 0.9209 | 0.9207 | 0.9192 |

The 100-epoch candidate won at seed 7; the selected candidate led at 42 and 311. These runs vary initialization/shuffling, not respondent splits. The original selection rule is retained; no post-test optimization.

## 6. Exact selected settings

| Parameter | Value |
|---|---|
| Configuration ID | `h128x64_a0.001_lr0.001_e300_tfidf` |
| Hidden sizes | (128,64) |
| Hidden / output activation | ReLU / softmax |
| Optimizer | Adam |
| Initial learning rate | 0.001 |
| L2 alpha | 0.001 |
| Batch size | 64 |
| Epochs | 300 |
| Seed | 42 |
| Early stopping | False; tol=0; n_iter_no_change=300 |
| Encoder | `PreprocessingConfig(text_weight="tfidf")` |
| Other encoder settings | ordinal Likert; unigram only; song_chars=False; min_df=3; max_terms=150; fixed colour palette; log price; missing_indicators=True; scale_numeric=True; min_option_fraction=0.0 |
| Class order | Baseball, Basketball, Soccer |
| CV average feature width | 444.4 ± 7.7 |
| CV average trainable parameters | 65,462.2 ± 985.7 |
| Full-development fitted widths | 484 → 128 → 64 → 3 |
| Full-development trainable parameters | 70,531 |

## 7. Evaluation metrics and complete standardized results

Accuracy measures the fraction correctly classified and matches the prediction task's scoring criterion. Macro-F1 is the unweighted mean of class F1 scores, with F1 the harmonic mean of precision and recall; it checks balanced classification rather than allowing one class to hide another's errors. Precision measures correctness among predictions of a class, recall measures the fraction of actual class observations recovered. Log loss is `-mean(log(p_true))`, using probabilities; it penalizes confident wrong predictions and complements the hard-label metrics. Confusion matrices reveal directional mistakes. Sample SD across folds describes variability.

### 7.1 Common comparison table

| Metric | Baseline CV | Selected CV (mean ± sample SD) | Selected pooled OOF | Selected frozen internal test |
|---|---:|---:|---:|---:|
| Training accuracy | 99.43% | 99.43% ± 0.23 pp | — | — |
| Training macro-F1 | 0.9943 | 0.9943 ± 0.0023 | — | — |
| Training log loss | 0.0105 | 0.0101 ± 0.0044 | — | — |
| Validation/test accuracy | 90.52% ± 1.87 pp | **92.25% ± 1.00 pp** | 92.24% | **90.23%** |
| Validation/test macro-F1 | 0.9051 ± 0.0185 | **0.9221 ± 0.0098** | 0.9221 | **0.9024** |
| Validation/test log loss | 0.3458 ± 0.1164 | 0.3444 ± 0.0837 | 0.3445 | 0.6172 |
| Correct/total held-out | — | — | 642/696 | 157/174 |

CV accuracy improvement from baseline: 1.73 percentage points. Macro-F1 improvement: 0.0170. The tuned MLP exceeded fixed preprocessing reference scores (logistic 0.914, forest 0.909 macro-F1), but those are not tuned final competing models. The report must obtain those separately.

### 7.2 Individual validation folds (selected model, seed 42)

| Fold | Train rows | Val rows | Features | Parameters | Train acc. | Val acc. | Val macro-F1 | Val log loss |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 555 | 141 | 448 | 65,923 | 0.9928 | 0.9220 | 0.9220 | 0.3367 |
| 2 | 555 | 141 | 433 | 64,003 | 0.9982 | 0.9078 | 0.9076 | 0.3696 |
| 3 | 558 | 138 | 454 | 66,691 | 0.9928 | 0.9275 | 0.9274 | 0.4196 |
| 4 | 558 | 138 | 444 | 65,411 | 0.9928 | 0.9348 | 0.9340 | 0.2048 |
| 5 | 558 | 138 | 443 | 65,283 | 0.9946 | 0.9203 | 0.9198 | 0.3915 |

Mean fold metrics equally weight each fold; pooled OOF metrics weight individual rows. They are close but not identical. All 696 rows received exactly one prediction from a fold model that did not see that row or its respondent during fitting.

### 7.3 Per-class performance and confusion matrices

| Sport | OOF precision | OOF recall | OOF F1 | Test precision | Test recall | Test F1 |
|---|---:|---:|---:|---:|---:|---:|
| Baseball | 0.9177 | 0.9138 | 0.9158 | 0.8966 | 0.8966 | 0.8966 |
| Basketball | 0.9218 | 0.9655 | 0.9432 | 0.8710 | 0.9310 | 0.9000 |
| Soccer | 0.9279 | 0.8879 | 0.9075 | 0.9444 | 0.8793 | 0.9107 |

OOF support 232 per class; reserved support 58 per class. Rows are actual and columns predicted.

**Development OOF confusion matrix** (642 correct, 54 incorrect):

| Actual / predicted | Baseball | Basketball | Soccer |
|---|---:|---:|---:|
| Baseball | 212 | 7 | 13 |
| Basketball | 5 | 224 | 3 |
| Soccer | 14 | 12 | 206 |

**Reserved internal test confusion matrix** (157 correct, 17 incorrect):

| Actual / predicted | Baseball | Basketball | Soccer |
|---|---:|---:|---:|
| Baseball | 52 | 5 | 1 |
| Basketball | 2 | 54 | 2 |
| Soccer | 4 | 3 | 51 |

OOF error analysis: Baseball–Soccer confusion accounts for 27/54 errors in both directions combined. Basketball had the highest recall, 224/232 (96.55%), while Soccer had the lowest, 206/232 (88.79%). The reserve shows Basketball again has highest recall but lower precision, with eight false positives (five Baseball, three Soccer); Soccer has lowest recall, 51/58, and high precision. Unlike OOF, the largest combined pairwise reserve confusion is Baseball–Basketball (7/17 errors), not Baseball–Soccer. Do not assert the cause of errors from aggregate matrices alone. Differences in song/colour/food associations, missingness and student vs instructor populations are plausible weaknesses, not demonstrated causes.

### 7.4 Overfitting, convergence and generalization

Selected mean training macro-F1 0.9943 vs validation 0.9221 (gap 0.0721); training log loss 0.0101 vs validation 0.3444. This supports a generalization gap despite good held-out classification. The training loss curves show steep initial decline, then slower change. All 165 tuning-stage fits reached their fixed epoch budgets and produced a maximum-iteration warning. Classification performance did not consistently benefit from more epochs, and log loss often worsened. Stronger regularization/shorter training were examined rather than ignored.

The frozen candidate's reserve accuracy is 2.02 percentage points below the CV mean, macro-F1 decreases 0.0197, and log loss increases 0.2728 to 0.6172. The higher log loss indicates weaker true-class probability assignments and is consistent with more confident errors, but does not by itself establish calibration quality. These are different groups, not matched folds, so do not treat the difference as a statistical significance result.

The reserve score was computed only after freezing the selected model and encoder, with no changes afterward in the recorded evaluation. The previous proposal/EDA split mismatch means some reserve examples may have been inspected historically; the true official instructor population may also differ. Therefore 90.23% is an estimate of possible unseen performance if this model is selected, not measured official accuracy. Do not use reserve performance to retune or choose among models; comparison should use development CV under the common protocol.

## 8. Deployment and verification

The frozen candidate was trained with the exact selected profile on all 696 development rows, not on reserve rows. Export uses the paired fitted encoder, exact class and feature order, float64 weight matrices and biases, metadata and encoder SHA-256 digest. `NumpyMLP` performs affine transforms, ReLU and stable softmax; it checks dimensions, feature order, finite weights and encoder digest. The inference entry point reads the CSV as strings (literal missing markers preserved), ignores extra/label columns, retains row order, and returns a Python list of sport names. Paths are relative to source, not current working directory. No pickle, external ML imports, network or training at prediction time.

| Deployment evidence | Recorded result |
|---|---|
| `mlp_model.npz` | 547,557 bytes |
| `mlp_preprocessing.npz` | 3,798 bytes |
| Complete staged package | 570,825 bytes (<10 MB) |
| 60 predictions, cold process | 0.295 s (<60 s) |
| Inside predict_all (includes load/CSV) | 0.014 s |
| Probability parity vs sklearn | Max difference 0.0 in recorded run; tolerance 1e-12 |
| Label parity | 100% on 696 development + 2 synthetic rows |
| Automated tests | 6 deployment + 6 MLP + 9 shared = 21 reported passing |
| Reproducibility | Both NPZs regenerated byte-for-byte in recorded environment (Codex report) |

Parity verifies implementation agreement, NOT prediction correctness on new data. Tests cover fold isolation, complete OOF coverage, class order, dimensions, parameter count, metric aggregation, deterministic fits, artifact correspondence, serialization, synthetic blanks/unseen tokens, empty batch, CSV order, label omission, runtime, restricted imports and a standalone subprocess run from a different directory with networking blocked. No prohibited imports appear in the inference path. The team's root `pred.py` was intentionally unchanged because model selection is a team decision.

If MLP wins, stage the exact frozen candidate from the repo root:

```bash
python -m neural_network.stage_submission /tmp/csc311-mlp-submission
```

Use a new/empty destination. Submit the staged `pred.py`, `inference.py`, `preprocessing.py` and `artifacts/mlp_model.npz`, `artifacts/mlp_preprocessing.npz`, preserving layout. If the group explicitly chooses a full released-data refit after model selection and reserve evaluation, refit both encoder and network together and repeat export/parity/standalone checks; the reserve score is the score of the earlier development-only candidate, not of a newly refitted artifact. Do not silently substitute a different trained model.

## 9. Source evidence, figures and reproduction

All links below point to the actual repository artifacts. Use the figures as evidence, not decorative graphics.

| Evidence | Use |
|---|---|
| [FINDINGS.md](https://github.com/vigneshkhajuria/csc311-project-/blob/feature/neural-network/neural_network/results/FINDINGS.md) | Full experimental narrative, tables, OOF and reserve analysis. |
| [cv_results.csv](https://github.com/vigneshkhajuria/csc311-project-/blob/feature/neural-network/neural_network/results/cv_results.csv) and [cv_summary.csv](https://github.com/vigneshkhajuria/csc311-project-/blob/feature/neural-network/neural_network/results/cv_summary.csv) | Exact fold-level metrics and aggregate statistics, all configurations, seeds, timing and warning text. |
| [best_config.json](https://github.com/vigneshkhajuria/csc311-project-/blob/feature/neural-network/neural_network/results/best_config.json) | Exact selected settings, profiles and selection rule metadata. |
| [evaluation.json](https://github.com/vigneshkhajuria/csc311-project-/blob/feature/neural-network/neural_network/results/evaluation.json) | Selected development OOF performance. |
| [test_results.json](https://github.com/vigneshkhajuria/csc311-project-/blob/feature/neural-network/neural_network/results/test_results.json) | Frozen reserve aggregates and artifact hashes; no individual responses/predictions. |
| [Architecture comparison](https://github.com/vigneshkhajuria/csc311-project-/blob/feature/neural-network/neural_network/results/architecture_comparison.png) | Seven architectures, validation F1 ± fold SD; capacity vs generalization. |
| [Regularization curve](https://github.com/vigneshkhajuria/csc311-project-/blob/feature/neural-network/neural_network/results/regularization_curve.png) | Training and validation macro-F1 vs alpha for two architectures. |
| [Training duration](https://github.com/vigneshkhajuria/csc311-project-/blob/feature/neural-network/neural_network/results/training_duration.png) | Train/validation F1 vs fixed epochs; no monotone validation gain. |
| [Loss curves](https://github.com/vigneshkhajuria/csc311-project-/blob/feature/neural-network/neural_network/results/loss_curve.png) | Training objective by fold for baseline and selected; distinguish this from validation log loss. |
| [Preprocessing comparison](https://github.com/vigneshkhajuria/csc311-project-/blob/feature/neural-network/neural_network/results/preprocessing_comparison.png) | TF-IDF vs default, compact and bigram profiles. |
| [OOF confusion matrix](https://github.com/vigneshkhajuria/csc311-project-/blob/feature/neural-network/neural_network/results/confusion_matrix.png) | Error patterns on 696 development rows, NOT reserve confusion matrix. |
| [README and deployment API](https://github.com/vigneshkhajuria/csc311-project-/blob/feature/neural-network/neural_network/README.md) | Reproduction, deployment and parity evidence. |

Recorded environment: Python 3.14.4, NumPy 2.5.5, pandas 3.1.1, scikit-learn 1.9.1, SciPy 1.18.1, matplotlib 3.11.2, threadpoolctl 3.8.0. Versions are recorded rather than fully pinned. Commands (repo root, correct branch):

```bash
python -m pip install -r requirements.txt
python -m neural_network.train
python -m neural_network.tune
python -m neural_network.evaluate
python -m neural_network.export
python -m unittest neural_network.test_deployment neural_network.test_mlp -v
python -m unittest discover -s tests -v
```

Use `--out DIRECTORY` for tuning/evaluation together to reproduce evidence elsewhere instead of overwriting committed results. `export --out DIRECTORY` regenerates candidate archives; this is development-only training. Preserve the frozen reserve aggregates and do not repeatedly evaluate them for decisions. Training scripts: `train.py`, `tune.py`, `evaluate.py`; export and runtime: `export.py`, `inference.py`, `pred_mlp.py`, `stage_submission.py`; tests: `test_mlp.py`, `test_deployment.py` (all under `neural_network/`). Shared files are listed in the companion log. The code.zip should contain all relevant development .py/.ipynb files and exclude data/; the prediction package is a separate submission. Include other developers' relevant code as appropriate.

## 10. Report-writing guidance and outstanding team decisions

The instructor's template limits Executive Summary to 1/4 page, Data Exploration to 2 pages, Methodology to 3 pages and Results to 1 page. Do not copy the entire log into the final report. Use the shared preprocessing and protocol once, then a concise MLP description and tuning table. For the 1.0-mark hyperparameter criterion, include the actual ranges and staged strategy, meaningful measured comparisons (TF-IDF improvement and architecture/regularization/epoch trade-offs), and selection justification. Explain why accuracy and macro-F1 are used, with log loss as a complementary metric. Include a common table comparing all tuned families and the final selected model's error matrix or representative aggregate errors. Provide a single-number projected official accuracy with empirical support, not a range. The final model in the report must match the prediction submission.

The report writer still needs the tuned softmax and random forest logs, confirmation of their actual preprocessing and evaluation protocol, the team's final selection, and each student's personal contribution/learning statement. Do not assume that the reference classifiers are the final models or that the MLP has won. If the team selects a different model, use that model's evidence for the final official accuracy estimate and prediction package.

## 11. Contributions, limitations and AI disclosure

The student coordinated the shared preprocessing work and took responsibility for the MLP development, tuning, evaluation and deployment; Codex inspected the repository, implemented and ran the code, generated figures, tests and experimental evidence, exported the model and performed the reserved evaluation. ChatGPT helped plan and review the methodology, implementation and evidence, and consolidated the two handover documents. These are transparent descriptions of the recorded workflow; the student should personally confirm the actual contribution and lesson learned before the writer includes a maximum-three-sentence individual statement. A possible lesson to confirm: grouped validation and fold-fitted transformations are necessary for defensible evaluation, and better classification accuracy does not necessarily imply better probability quality.

Limitations: small student sample, high capacity relative to sample size, repeated selection on development folds, earlier split exposure, cultural distribution shift, missing responses and unseen vocabulary, and uncertain transfer to instructors. No claim of statistical superiority over the other models, no grade guarantee and no known official test accuracy. This log is based on source review and existing results; the tests, export byte parity and timings were reported by Codex/recorded in the repository, not independently rerun during compilation.
