# CSC311 — Independent EDA and shared preprocessing development log

**Purpose:** Evidence handover to the final report writer. This is a detailed development record, not the final two-page Data Exploration section. It describes the shared pipeline as implemented, including decisions that were tested and alternatives rejected. The MLP-specific experiments and reserved test results are in the companion `MLP_DEVELOPMENT_LOG.md`.

**Source:** Repository [shared preprocessing commit 9b9d0d0](https://github.com/vigneshkhajuria/csc311-project-/commit/9b9d0d033a991191ed8e73c5b91d977be3fca9a5). The numerical results below are the recorded experiment outputs, not newly rerun experiments.

## 1. Report writer's summary

The task is multiclass supervised classification of Baseball, Basketball and Soccer from survey responses. The survey combines structured ratings, multi-select categories and culturally dependent short text. The independent EDA confirmed substantial differences between sports in ease of learning, injury risk, venues, seasons, colour, food, songs, emotions and price. It also found incomplete rows, inconsistent formatting, highly sparse text vocabularies and a heavily right-skewed ticket-price field. These findings motivated a fold-fitted mixed-feature encoder with ordinal ratings, multi-hot categories, normalized text, log-transformed prices and explicit missingness indicators. Fifteen preprocessing configurations were evaluated using two fixed reference classifiers on the same five grouped development folds. The default was chosen as a robust shared starting point rather than a universally optimal representation; the MLP subsequently benefited from TF-IDF. No reserved feature values or scores were used in the independent EDA or preprocessing selection.

## 2. Chronology and decisions

| Stage | Action and motivation | Outcome |
|---|---|---|
| Existing work inspection | The earlier `eda.py` and proposal described transformations but did not expose a reusable fit/transform interface. | Preserved the earlier EDA and implemented independent scripts and a shared encoder. |
| Protocol reconciliation | The proposal used seed 311 and a 70/15/15 split; repository EDA used seed 42 and an 80/20 split. Different splits would make model comparisons inconsistent. | Adopted the repository's exact seed-42 split and five-fold GroupKFold. Documented earlier exposure risk rather than claiming a pristine holdout. |
| Independent data audit | Examined development feature types, missingness, distributions, associations, vocabulary and parsing failures. | Identified feature-specific transformations and reasonable candidates for validation. |
| Candidate implementation | Implemented deterministic, configurable transformations with train-only fitted state. | One encoder can support all three model families and NumPy/pandas-only deployment. |
| Controlled comparison | Changed individual preprocessing settings and then tested promising combinations using fixed reference estimators. | Default balanced performance across both references; model-specific alternatives remain available. |
| Verification and handover | Tested splits, alignment, unseen input, leakage, serialization and restricted imports; documented the API. | Nine shared tests reported passing; shared code pushed to `main`. |

## 3. Dataset structure and common evaluation protocol

- Raw file: `data/csc311_project_training_202609.csv`.
- 870 observations, 290 distinct respondents. Each respondent supplies exactly one row for each sport. Each class has 290 observations.
- 12 question features, plus `id` (group identifier) and `label` (target). Neither ID nor target is encoded as a feature.
- Canonical partition: take unique respondent IDs in their first-occurrence order; permute using `np.random.default_rng(42)`; reserve the first `int(round(n * 0.2))` IDs. Preserve source row order. The split is defined before transformations or row filtering.
- Development: 232 respondents, 696 rows, 232 per sport. Internal reserve: 58 respondents, 174 rows, 58 per sport. No respondent overlaps partitions.
- Development CV: five-fold `GroupKFold` on respondent IDs. Two folds have 555 training / 141 validation rows; three have 558 training / 138 validation rows. Each respondent's three observations stay together. Each development row appears in exactly one validation fold.
- The encoder is fitted independently on each training fold. The validation fold is transformed using that unchanged fitted state. Refit encoder and chosen model together on all 696 development rows for a frozen candidate.
- Historical proposal and repository EDA used different partitions; some current reserve respondents may have been examined earlier. Do not claim that the internal reserve was never examined across the entire project. The independent EDA and preprocessing experiments did not inspect reserve feature values or score reserve predictions; the official instructor test set remains unseen. The later MLP reserve evaluation is separate.
- Development-wide aggregate EDA motivates candidates; repeated tuning on the same folds means CV scores are exploratory, not independent final test estimates. Fold SD measures variability, not a confidence interval.

## 4. Independent EDA: measured findings

### 4.1 Feature inventory and distribution

| Field | Type | Development evidence | Implication |
|---|---|---|---|
| Ease of recreational entry | Numeric 0–10 | 689 valid; median 5, mean 5.408, SD 2.353; two valid fractional responses. Class medians 4/6/7. | Preserve numeric order and fractions; do not bin unnecessarily. |
| Strategy/planning | Ordinal 1–5 | 688 valid; mean 3.799; class means 3.537/3.890/3.970. | Ordinal encoding captures ordered agreement. |
| Injury risk | Ordinal 1–5 | 689 valid; mean 3.475; class means 2.838/3.795/3.788. | Useful separation of Baseball from other sports. |
| Individual brilliance vs teamwork | Ordinal 1–5 | 688 valid; mean 3.385; class means 3.707/3.570/2.883. | Retain complementary signal. |
| Venue | Multi-select | Indoor selected by 95.3% of Basketball and 21.6% of Baseball rows. | Multi-hot preserves simultaneous selections. |
| Season | Multi-select | Winter chosen by 57.8% of Basketball rows and under 7% for each other sport. | Seasonal indicators are discriminative. |
| Music genre | Multi-select | Class-dependent option frequencies; three rare music options were screening candidates. | Keep individual genre indicators; compare rare-option pruning. |
| Food/drink | Free text | `hotdog` occurs in 62.5% of Baseball rows. | Normalize spelling and retain word signal. |
| Colour | Free text, near categorical | Basic colours (especially orange, green, blue) differentiate classes. | Fixed multi-colour palette rather than exact answer categories. |
| Song | Free text | 112 normalized missing; 594 unigram types (376 in only one document); 760 bigram types (580 singletons). `waka` appears in 47.8% of Soccer rows. | Use recurring title/artist tokens and missingness; compare word/character n-grams. |
| Feeling | Free text | 656 unigram types (363 singletons), 1,604 bigrams (1,317 singletons); excited: 8.6/36.6/42.2%; bored: 25.9/6.0/9.5%. | Recurring words capture useful emotional associations. |
| Ticket price | Free-text numeric | 658 usable amounts; median 100, mean 247.541, SD 668.225, skew 10.874, max 10,000; 89 Tukey outliers. Class medians 50/150/200. | Explicit parser, log transform and missingness handling. |

Class order throughout: Baseball / Basketball / Soccer. Checkbox and text rates use all rows in each class, including missing responses. Numeric statistics are calculated among valid observed values.

No invalid nonblank ease or Likert responses were found. Largest absolute Pearson correlation among the five numeric/ordinal fields was 0.305 (strategy/injury); largest absolute Spearman was 0.311 (same pair). No exact duplicate or complementary checkbox-indicator pairs were found. The evidence does not justify dropping all but a few structured features. Ease and injury had standardized class gaps near one within-class SD; exploratory mutual information was 0.099 and 0.102 nats respectively (ease binned into quintiles). These are marginal associations, not proof of causation or nonlinear interactions.

### 4.2 Data quality and missingness

There were no exact duplicate development rows including ID and label, six repeated question-only rows after the first occurrence, 114 rows with at least one normalized missing marker and seven entirely blank rows. Retain all rows: a complete-case approach would discard information and would not meet the requirement to predict every input row.

| Field | Literal blanks | Additional markers | Total missing | Baseball | Basketball | Soccer |
|---|---:|---:|---:|---:|---:|---:|
| Ease | 7 | 0 | 7 | 3 | 3 | 1 |
| Strategy | 8 | 0 | 8 | 3 | 4 | 1 |
| Injury | 7 | 0 | 7 | 3 | 3 | 1 |
| Individual brilliance | 8 | 0 | 8 | 3 | 4 | 1 |
| Venue | 7 | 0 | 7 | 3 | 3 | 1 |
| Season | 7 | 0 | 7 | 3 | 3 | 1 |
| Music | 7 | 0 | 7 | 3 | 3 | 1 |
| Food | 11 | 4 | 15 | 6 | 8 | 1 |
| Colour | 7 | 6 | 13 | 7 | 4 | 2 |
| Song | 17 | 95 | 112 | 55 | 42 | 15 |
| Feeling | 8 | 0 | 8 | 4 | 3 | 1 |
| Price | 7 | 0 | 7 | 3 | 3 | 1 |

Song absence is class-dependent (23.7%, 18.1%, 6.5% by class), and had the largest missingness mutual information (0.021 nats). Price missingness in this table counts blanks/markers only; the actual numeric parser rejects additional ambiguous or invalid responses, leaving 38 unusable amounts. Do not conflate the two missingness definitions.

### 4.3 Ticket-price parsing audit

The previous EDA often extracted the first number, potentially interpreting a rating scale or one of several conditional amounts as a ticket price. The independent implementation accepts nonnegative nominal numeric amounts, currency symbols, CAD/USD labels, grouping separators, decimals, simple qualifiers, `k` suffixes and standalone English number words zero through ninety-nine. It averages ascending dash/“to” ranges, maps explicit zero/refusal without a conditional amount to zero, and rejects rating scales, ambiguous separators, mixed-currency ranges, reversed ranges, negative/nonfinite amounts and competing scenarios. Vague text stays missing. Monetary units are pooled nominally rather than converted using an assumed exchange rate. Large finite prices are not automatically errors.

| Parsing result | Count |
|---|---:|
| Currency amount | 364 |
| Plain/qualified number | 223 |
| Range midpoint | 37 |
| Explicit zero/refusal | 28 |
| Number words | 4 |
| Thousands suffix | 2 |
| Ambiguous text | 18 |
| Conditional amounts | 7 |
| Missing | 7 |
| Non-price number | 3 |
| Reversed range | 3 |

Coverage 658/696 (94.5%); 79 usable values are zero. The 95th and 99th observed quantiles are 1,000 and 2,000. The final shared default uses `log1p(price)` to compress the upper tail without dropping high responses or losing zero values; raw and 95th-percentile clipping were tested as alternatives.

## 5. Exact preprocessing implementation and rationale

The shared default is `PreprocessingConfig()` in `preprocessing.py`. It is a starting configuration, **not** a requirement for all models to use identical text weighting. The final MLP uses `PreprocessingConfig(text_weight="tfidf")`; see its companion log.

| Operation | Exact default | Motivation |
|---|---|---|
| Input | Named survey-question columns; CSV strings with `keep_default_na=False, dtype=str` | Preserve literal missing markers, avoid positional assumptions, ignore ID/label/extra columns. |
| Normalization | Unicode NFKC, casefold, whitespace normalization, curly apostrophe normalization; field-specific absence; known redacted bracket phrases removed in text tokenization | Merge formatting differences without treating meaningful negatives as missing. `nothing` in feelings and `no particular type` in music can be meaningful. |
| Ease and Likert | Valid ease in [0,10]; ordered agreement maps 1–5; invalid/missing to NaN, then fold median (zero fallback if no observed training values) | Preserve ordering and valid fractions; no arbitrary buckets. |
| Price | Parser above; log1p then fold median imputation | Compress large upper tail, retain zero and avoid guessing ambiguous responses. |
| Numeric scaling | Standardize after imputation using fold mean and population SD (zero SD fallback 1); internally divide by a bounded training-derived unit for numerical robustness | Avoid price/ratings dominating gradient-based models; scaling is applied only to numeric columns. |
| Venue/season/music | Comma/semicolon split, normalized deduplicated options, multi-hot for fold-observed categories; no default frequency pruning | Preserve multiple selections; unknown options ignored. |
| Colour | Fixed palette (including gray alias for grey), multiple recognized words; `<other>` when present but no recognized colour | Basic categories carry signal; avoids sparse exact strings. |
| Food/song/feeling | Unicode word tokenization, hot-dog normalization for food; binary unigram presence, training document frequency at least 3, at most 150 terms per field | Rare text terms are common; frequency screening limits width and reduces noise. |
| Missingness | Separate flag for each question by default; missing/unparseable numeric values imputed; absent text/checkbox blocks zero | Preserve potential signal and maintain row coverage. |
| Feature selection/order | Frequency-based vocabulary ranked by training document count and lexical tie-break; deterministic sorted feature order; no label-driven feature selection in encoder | Prevent leakage, reproducible input alignment. |

TF-IDF option: for each of food, song and feeling (and colour only if text mode is enabled), multiply term count by `log((1+n_train)/(1+df_train))+1`, then L2-normalize each field's row vector when nonzero. This uses only training-fold document frequencies. Colour palette and multi-select blocks remain binary. Other configurable options are ordinal vs one-hot Likert, counts, bigrams, song character 3–4-grams, compact vocabulary, raw/clipped price, missing flags, numeric scaling and checkbox frequency threshold.

The default representation averaged 444.4 ± 7.7 features over folds and had 484 features when fitted on all development rows. The compact vocabulary averaged 277.6 features. Width may change across folds because each vocabulary is learned independently; validation and training within a fold have the same width and order.

## 6. Preprocessing experiments: design and results

The comparisons used five identical respondent folds and freshly fitted preprocessing within each fold. Reference logistic regression used L2 multinomial logistic regression (C=1, L-BFGS, max_iter=1500). Reference forest used 100 trees, max depth 12, minimum leaf size 2, seed 42, one worker. These settings were fixed to isolate preprocessing effects; these are NOT the team's tuned final logistic and forest results. The staged search evaluated 13 single/default variants and two combined variants (15 total), using both classifiers. The script ranks individual alternatives within each reference family and combines two compatible high-ranking changes; the recorded run contains one combined variant per reference family, evaluated on both references.

Mean validation macro-F1 ± sample fold SD (rounded; source `docs/PREPROCESSING_DECISIONS.md`):

| Variant | Logistic | Forest | Mean width |
|---|---:|---:|---:|
| Default | 0.914 ± 0.022 | 0.909 ± 0.031 | 444.4 |
| Likert one-hot | 0.909 ± 0.017 | 0.913 ± 0.032 | 456.4 |
| Counts | 0.912 ± 0.024 | 0.912 ± 0.027 | 444.4 |
| TF-IDF | 0.912 ± 0.021 | 0.911 ± 0.028 | 444.4 |
| Bigrams | 0.918 ± 0.022 | 0.901 ± 0.038 | 514.0 |
| Song character n-grams | 0.898 ± 0.035 | 0.903 ± 0.027 | 476.8 |
| Compact vocabulary (min_df=5, max_terms=75) | 0.915 ± 0.017 | 0.911 ± 0.019 | 277.6 |
| Colour as ordinary text | 0.914 ± 0.017 | 0.907 ± 0.026 | 452.0 |
| Raw price | 0.914 ± 0.013 | 0.908 ± 0.029 | 444.4 |
| Clip price at training 95th percentile | 0.912 ± 0.029 | 0.912 ± 0.028 | 444.4 |
| No missing flags | 0.913 ± 0.017 | 0.917 ± 0.024 | 432.4 |
| No numeric scaling | 0.914 ± 0.026 | 0.909 ± 0.031 | 444.4 |
| Trim checkbox prevalence outside 5–95% | 0.914 ± 0.018 | 0.916 ± 0.022 | 441.8 |
| Bigrams + compact vocabulary | 0.913 ± 0.023 | 0.906 ± 0.025 | 289.0 |
| No missing flags + trim checkboxes | 0.913 ± 0.017 | 0.909 ± 0.027 | 429.8 |

Baseline train accuracy/macro-F1 were 0.987/0.987 for logistic and 0.962/0.962 for forest. Their mean validation accuracies were 0.914 and 0.909 respectively. The complete original decision record contains accuracy, training macro-F1 and fold SD for every preprocessing variant; use that source for additional values.

**Decisions after experiments:** Bigrams modestly improved logistic but reduced forest performance; no missing flags improved forest but had little effect on logistic. Combined variants did not preserve the individual gains. Compact vocabulary was competitive and useful as a smaller alternative. TF-IDF did not consistently improve the references; song character grams were weaker. Palette colour was at least as good as text on the references. Raw or clipped price offered little overall advantage; log was retained for robustness. Scaling had little measured effect on the references but provides sensible input scaling for an MLP. The shared default therefore balances interpretability and robustness; no claim that it is globally optimal. Later MLP validation selected TF-IDF on its own evidence.

## 7. Metrics, reproducibility and interface

Accuracy is the proportion correct and aligns with the prediction assignment; macro-F1 averages the class F1 scores equally to expose uneven class performance. Per-class precision and recall and confusion matrices are useful for error analysis. Log loss is a complementary probability-quality metric for the MLP (not a reported shared reference preprocessing metric). Use sample SD across folds to summarize stability, not to claim significance.

```python
from data_split import development_data, grouped_cv, separate_xy_groups
from preprocessing import SurveyPreprocessor, PreprocessingConfig

X, y, groups = separate_xy_groups(development_data())
for train, val in grouped_cv(groups):
    encoder = SurveyPreprocessor(PreprocessingConfig()).fit(X.iloc[train])
    X_train = encoder.transform(X.iloc[train])
    X_val = encoder.transform(X.iloc[val])
    # Fit estimator on X_train, y[train]; score on X_val, y[val].
```

The fit/transform API returns dense float64 matrices, preserves all input rows and exposes feature names. `save(path)` and `SurveyPreprocessor.load(path)` serialize versioned state as compressed NPZ/JSON, with pickle disabled. The fitted encoder must accompany its corresponding trained model; never fit a fresh encoder on inference data. The runtime module imports only standard library, NumPy and pandas. Nine shared tests were reported passing, covering split repeatability and group coverage, parser and normalization, unknown categories/words, blank inputs, alignment, training-only vocabulary/statistics, finite outputs, save/load parity and restricted imports. Default full-development encoder: 2,390 bytes; 60 rows transformed in about 3 ms in the recorded run.

Environment recorded: Python 3.14.4; NumPy 2.5.5; pandas 3.1.1; scikit-learn 1.9.1; SciPy 1.18.1; matplotlib 3.11.2; threadpoolctl 3.8.0. Versions are recorded, not fully pinned in root requirements. Commands (repository root):

```bash
python -m pip install -r requirements.txt
python eda_independent.py
python preprocessing_experiments.py
python -m unittest discover -s tests -v
```

EDA prints Markdown and generates `figures/development_distributions.png`; experiments generate `figures/preprocessing_folds.csv` and `figures/preprocessing_summary.csv`. These generated local outputs can be reproduced. The committed aggregate figure and documentation are below.

## 8. Report evidence and figures

| Source | Use in report |
|---|---|
| [EDA findings (full tables)](https://github.com/vigneshkhajuria/csc311-project-/blob/9b9d0d033a991191ed8e73c5b91d977be3fca9a5/docs/EDA_FINDINGS.md) | Feature types, balance, missingness, all numeric/text/checkbox distributions and parser counts. |
| [Development distributions figure](https://github.com/vigneshkhajuria/csc311-project-/blob/9b9d0d033a991191ed8e73c5b91d977be3fca9a5/docs/development_distributions.png) | Recommended EDA figure: boxplots of ease and log price by sport, plus missingness heatmap. Explain class differences and skew/missing handling; boxplots omit individual outlier dots. |
| [Preprocessing decisions](https://github.com/vigneshkhajuria/csc311-project-/blob/9b9d0d033a991191ed8e73c5b91d977be3fca9a5/docs/PREPROCESSING_DECISIONS.md) | All 15 comparisons, rationale and methodological limitations. |
| [Shared API](https://github.com/vigneshkhajuria/csc311-project-/blob/9b9d0d033a991191ed8e73c5b91d977be3fca9a5/PREPROCESSING.md) | Exact reproducible workflow and configuration options. |
| [EDA code](https://github.com/vigneshkhajuria/csc311-project-/blob/9b9d0d033a991191ed8e73c5b91d977be3fca9a5/eda_independent.py) | Source of measured EDA statistics. |
| [Encoder](https://github.com/vigneshkhajuria/csc311-project-/blob/9b9d0d033a991191ed8e73c5b91d977be3fca9a5/preprocessing.py) and [splitting](https://github.com/vigneshkhajuria/csc311-project-/blob/9b9d0d033a991191ed8e73c5b91d977be3fca9a5/data_split.py) | Exact implementation. |
| [Experiment code](https://github.com/vigneshkhajuria/csc311-project-/blob/9b9d0d033a991191ed8e73c5b91d977be3fca9a5/preprocessing_experiments.py) | Reproduce variant comparisons. |

### Rubric mapping and writing guidance

- Data Exploration (2 pages, 2 marks): describe the feature inventory and balance; explain missingness, inconsistencies and outliers; connect measured signal to transformations; explain grouped reserve isolation and the historical limitation. Use one compact feature/decision table and the aggregate distribution figure if space permits.
- Methodology (3 pages total across the team, 4 marks): describe shared split, encoder fitting and metric rationale once; explain how the actual model-specific profiles differ, then give each family's training and tuning evidence. Do not repeat all 15 reference experiments at length; summarize selected results and trade-offs. Reference classifiers do not substitute for tuning all three final families.
- Results (1 page total, 2 marks): compare the tuned models using their actual comparable metrics, select the model that will be submitted, analyze errors and provide a single evidence-backed estimate of official unseen accuracy. Do not use preprocessing reference scores as final model scores.
- Contributions and Learning: each member supplies their own accurate contribution/lesson (maximum three sentences each). Do not attribute the entire team's EDA to one person; earlier teammate EDA was preserved.
- References: cite course materials and relevant consulted sources/software using the provided report's citation format. Do not claim papers or tutorials were consulted if they were not.

## 9. Limitations and disclosure

The relatively small student sample and culturally specific associations may differ from instructor responses. Nominal currency pooling is approximate. The parser cannot interpret every free-text response, and vocabulary ignores unseen terms. Development-wide EDA and repeatedly reusing CV folds can produce optimistic scores; historical splitting changes compromise the ideal pristine internal reserve. No further tuning should be driven by reserved test scores. The report writer must distinguish the default shared encoder from each selected model-specific configuration and obtain the other developers' actual tuned results.

OpenAI Codex inspected the repository and development data, implemented and executed the EDA and preprocessing experiments, implemented the pipeline and tests, and drafted the recorded evidence. ChatGPT helped specify and review the methodology and consolidate this handover. The student coordinated the work, reviewed the outputs and arranged the common interface. This log consolidates existing code and recorded results; no experiments or tests were rerun to produce it. Confirm the personal contribution and learning statement with the student before submission.
