# Shared preprocessing decisions

## Protocol

Use the repository EDA's seed-42 80/20 respondent split. Start from unique IDs in first-occurrence order, permute with `np.random.default_rng(42)`, and reserve the first `int(round(n * 0.2))`. Keep source row order. This replaces the proposal's seed 311 and 70/15/15 allocation with 232 development respondents and 58 local reserve respondents. Five-fold `GroupKFold` operates on the development pool. Each fold has 46 or 47 validation respondents, with all three sports for each respondent. The experiments fit vocabulary, numeric statistics and option selection on the training rows of each fold.

The analysis audited source metadata and did not analyze reserve features or score reserve predictions. Earlier project work used other splitting protocols, including the instructor baseline's split after dropping incomplete rows. The canonical local reserve may therefore overlap earlier exploration or modelling. The official instructor data remains unseen. Development-wide aggregate EDA and repeated use of the same folds to choose variants make the scores exploratory. Use the sample standard deviations to describe fold-to-fold variation. The folds share training data and those SDs do not provide confidence intervals for differences.

## Recommended configuration

Start with `PreprocessingConfig()` for all three model families. Keep all records. Median-fill numeric amounts and ordinal ratings and standardize those columns after filling. Retain missingness flags. Encode checkbox options with one column per training-observed selection. Use the fixed multi-colour palette and binary unigrams for food, song and feeling, with terms occurring in at least three training documents and at most 150 terms per field. Apply `log1p` to nominal ticket price before the fold median and scaling. The default reached 0.914 logistic macro-F1 and 0.909 forest macro-F1. The narrower 5/75 vocabulary is a practical alternative, and removing missing flags is worth testing with the tuned forest.

| Decision | Evidence and trade-off |
| --- | --- |
| Preserve bounded fractional ease values and use ordinal Likert levels | The two fractional ease values were valid. No unexpected nonblank Likert spelling appeared. Ease and injury risk showed class gaps of about one within-class standard deviation. One-hot Likert helped the forest by about 0.4 percentage points in mean macro-F1 and cost about 0.4 points for logistic regression. |
| Keep checkbox options as multi-hot | Venue, winter and music options differed substantially by class. No exact duplicate or complementary pairs appeared. Screening at 5% mainly removes rare genres and improved the reference forest alone; the combined forest variant lost the gain. |
| Use feature-aware absence and retain fully blank rows | Song had 112 normalized missing responses with class-dependent rates. The no-flags variant improved the forest's mean macro-F1 by about 0.7 points, with little change for logistic. Keep flags as a shared default and treat the forest variant as a model-specific candidate. |
| Normalize Unicode, whitespace, case and known placeholders | Token matching merges formatting variants. Replace known redacted bracket phrases with spaces in text features. Preserve meaningful negative associations such as `nothing` in feeling and `no particular type` in music. Song-specific no-association markers count as absence. |
| Use binary words for food, song and feeling | Normalize the observed hot dog variants in food. Common song words capture title and artist signal without exact-title categories. Short feeling responses yield recognizable tokens without learning a stemming or synonym model. Count and TF-IDF did not consistently improve both estimators. Word bigrams improved logistic by 0.4 points and cost the forest 0.8 points. Song character grams cost about 1.6 points for logistic. These experiments changed shared word weighting across fields, with the character variant isolated to song. |
| Use a fixed colour palette | The strongest colour terms were basic colours, especially orange, green and blue. Recognize multiple palette words and alias grey to gray. Use an other feature when no word matches the palette. Vocabulary-based colour text did not outperform the palette on either reference. |
| Use log-transformed price and standardize numeric inputs | Observed price skew was 10.87, and the maximum was 100 times the median. Log compresses the upper tail while retaining differences and zero. Raw price and 95th-percentile clipping showed little net improvement. Numeric scaling made negligible difference here and gives the linear and neural model developers a consistent input scale. |

## Price parsing rules

1. Treat empty cells and generic missing markers as absent. Explicit zero or clear refusal, such as “nothing” and “not willing,” maps to 0 when it supplies no conditional amount. A vague qualifier such as “not much” has no numeric interpretation.
2. Accept plain nonnegative amounts and simple qualifiers such as “around,” “at most” and “under.” Take a stated limit as the scalar amount proxy. Accept dollar, pound and euro symbols, CAD/USD text, dollar/buck units, decimal points, valid comma or space thousands grouping, and the `k` suffix. Pool stated amounts in nominal units as an approximation. Exchange rates would require currency and timing information.
3. Use the midpoint of two ascending endpoints connected by a dash or “to” when they express one range. Retain a single monetary amount in prose. Reject multiple scenarios, explicitly mixed-currency ranges, and reversed endpoints. A numeric rating scale, percentage or unsupported numeric notation has no ticket-price meaning under this parser.
4. Accept standalone English amounts from zero through ninety-nine, including dollar units and hyphenated compounds. The observed spelled-out values fit this grammar. Text in other formats and languages stays missing when there is no supported amount.
5. Reject negatives, nonfinite amounts and ambiguous separators. Keep large finite amounts, including the observed nominal 10,000. The raw and log profiles retain that upper tail. The clipping alternative learns a 95th-percentile cap exclusively on the training fold.

The previous EDA took the first number for many multi-number answers and could read a rating scale as a price. The shared parser withholds a scalar for ambiguous cases and recognizes written numbers and “to” ranges. It also uses field-specific missing markers, measures signal from the canonical development rows, and uses training medians for ordinal values instead of the previously proposed mode. Price coverage and failure counts are in the audit. [EDA findings](EDA_FINDINGS.md)

## Grouped validation results

Each cell reports mean ± sample SD across the same five development folds. Model parameters were fixed within a model family. Logistic used sklearn's L2 multinomial logistic regression with `C=1`, `lbfgs`, and `max_iter=1500`. The forest used 100 trees, depth 12, minimum leaf size 2 and seed 42. The first stage changed one preprocessing setting at a time, except that minimum document count and cap were reduced together. The second stage combined two high-ranking individual alternatives for each reference model, then ran both combinations with both models. Exact settings, training and validation metrics, dimensions, and timing for every fold are in the CSV produced by `preprocessing_experiments.py`.

| Variant | Model | Train acc. | Train macro-F1 | Val. acc. | Val. macro-F1 | Features |
| --- | --- | --- | --- | --- | --- | --- |
| baseline | forest | 0.962 ± 0.006 | 0.962 ± 0.006 | 0.909 ± 0.031 | 0.909 ± 0.031 | 444.4 ± 7.7 |
| baseline | logistic | 0.987 ± 0.003 | 0.987 ± 0.003 | 0.914 ± 0.023 | 0.914 ± 0.022 | 444.4 ± 7.7 |
| bigrams | forest | 0.958 ± 0.007 | 0.958 ± 0.007 | 0.902 ± 0.038 | 0.901 ± 0.038 | 514.0 ± 0.0 |
| bigrams | logistic | 0.987 ± 0.003 | 0.987 ± 0.003 | 0.918 ± 0.022 | 0.918 ± 0.022 | 514.0 ± 0.0 |
| clipped price | forest | 0.962 ± 0.006 | 0.962 ± 0.006 | 0.912 ± 0.028 | 0.912 ± 0.028 | 444.4 ± 7.7 |
| clipped price | logistic | 0.987 ± 0.004 | 0.987 ± 0.004 | 0.912 ± 0.029 | 0.912 ± 0.029 | 444.4 ± 7.7 |
| colour text | forest | 0.963 ± 0.005 | 0.963 ± 0.005 | 0.908 ± 0.026 | 0.907 ± 0.026 | 452.0 ± 8.3 |
| colour text | logistic | 0.987 ± 0.003 | 0.987 ± 0.003 | 0.914 ± 0.017 | 0.914 ± 0.017 | 452.0 ± 8.3 |
| counts | forest | 0.962 ± 0.007 | 0.962 ± 0.007 | 0.912 ± 0.028 | 0.912 ± 0.027 | 444.4 ± 7.7 |
| counts | logistic | 0.987 ± 0.002 | 0.987 ± 0.002 | 0.912 ± 0.024 | 0.912 ± 0.024 | 444.4 ± 7.7 |
| forest:no missing flags+trim checkboxes | forest | 0.962 ± 0.006 | 0.962 ± 0.006 | 0.909 ± 0.027 | 0.909 ± 0.027 | 429.8 ± 7.7 |
| forest:no missing flags+trim checkboxes | logistic | 0.984 ± 0.004 | 0.984 ± 0.004 | 0.914 ± 0.017 | 0.913 ± 0.017 | 429.8 ± 7.7 |
| likert onehot | forest | 0.964 ± 0.006 | 0.964 ± 0.006 | 0.914 ± 0.032 | 0.913 ± 0.032 | 456.4 ± 7.7 |
| likert onehot | logistic | 0.992 ± 0.003 | 0.992 ± 0.003 | 0.909 ± 0.017 | 0.909 ± 0.017 | 456.4 ± 7.7 |
| logistic:bigrams+smaller vocab | forest | 0.965 ± 0.003 | 0.965 ± 0.003 | 0.907 ± 0.025 | 0.906 ± 0.025 | 289.0 ± 0.0 |
| logistic:bigrams+smaller vocab | logistic | 0.985 ± 0.001 | 0.985 ± 0.001 | 0.914 ± 0.023 | 0.913 ± 0.023 | 289.0 ± 0.0 |
| no missing flags | forest | 0.964 ± 0.005 | 0.964 ± 0.005 | 0.916 ± 0.024 | 0.917 ± 0.024 | 432.4 ± 7.7 |
| no missing flags | logistic | 0.986 ± 0.004 | 0.986 ± 0.004 | 0.914 ± 0.017 | 0.913 ± 0.017 | 432.4 ± 7.7 |
| no numeric scaling | forest | 0.962 ± 0.006 | 0.962 ± 0.006 | 0.909 ± 0.031 | 0.909 ± 0.031 | 444.4 ± 7.7 |
| no numeric scaling | logistic | 0.987 ± 0.003 | 0.987 ± 0.003 | 0.914 ± 0.026 | 0.914 ± 0.026 | 444.4 ± 7.7 |
| raw price | forest | 0.962 ± 0.006 | 0.962 ± 0.006 | 0.908 ± 0.030 | 0.908 ± 0.030 | 444.4 ± 7.7 |
| raw price | logistic | 0.988 ± 0.003 | 0.988 ± 0.003 | 0.914 ± 0.013 | 0.914 ± 0.013 | 444.4 ± 7.7 |
| smaller vocab | forest | 0.966 ± 0.005 | 0.966 ± 0.005 | 0.911 ± 0.019 | 0.911 ± 0.019 | 277.6 ± 3.9 |
| smaller vocab | logistic | 0.985 ± 0.002 | 0.985 ± 0.002 | 0.915 ± 0.017 | 0.915 ± 0.017 | 277.6 ± 3.9 |
| song chars | forest | 0.953 ± 0.004 | 0.953 ± 0.004 | 0.904 ± 0.026 | 0.903 ± 0.027 | 476.8 ± 7.6 |
| song chars | logistic | 0.987 ± 0.002 | 0.987 ± 0.002 | 0.898 ± 0.035 | 0.898 ± 0.035 | 476.8 ± 7.6 |
| tfidf | forest | 0.965 ± 0.004 | 0.965 ± 0.004 | 0.911 ± 0.028 | 0.911 ± 0.028 | 444.4 ± 7.7 |
| tfidf | logistic | 0.984 ± 0.003 | 0.984 ± 0.003 | 0.912 ± 0.021 | 0.912 ± 0.021 | 444.4 ± 7.7 |
| trim checkboxes | forest | 0.963 ± 0.003 | 0.963 ± 0.003 | 0.917 ± 0.022 | 0.916 ± 0.022 | 441.8 ± 7.7 |
| trim checkboxes | logistic | 0.987 ± 0.003 | 0.987 ± 0.003 | 0.914 ± 0.018 | 0.914 ± 0.018 | 441.8 ± 7.7 |

The compact vocabulary reduced mean fold width from 444.4 to 277.6, with mean macro-F1 of 0.915 for logistic and 0.911 for the forest. Neither paired change was the best result for its reference model. The estimator settings were fixed to compare preprocessing. The team still needs to tune and compare its three model families, including its MLP. Some fields contain named songs and culture-dependent associations. These may behave differently in the official instructor population. The available folds also leave uncertainty about whether small score changes will replicate.

## Reproduction and AI assistance

The recorded environment used Python 3.14.4, NumPy 2.5.5, pandas 3.1.1, scikit-learn 1.9.1, SciPy 1.18.1, matplotlib 3.11.2, and threadpoolctl 3.8.0. Run the independent EDA, experiments and unit tests from the repository root. The default encoder fitted on all 696 development rows produced 484 columns and a 2,390-byte artifact. Its 60-row transform took about 0.003 seconds in the verification run. The inference smoke test blocked imports of sklearn, PyTorch and TensorFlow. Only aggregate evidence is included in this contribution. [Commands and examples](../PREPROCESSING.md)

OpenAI Codex inspected the repository and development data, implemented the shared pipeline, EDA, experiments and tests, ran the analyses and examples, and drafted the documentation from the measured results.
