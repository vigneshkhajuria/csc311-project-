# Independent development data exploration

The source has 870 rows, 290 respondents and 12 questions plus ID and label. Each respondent has exactly one row per sport. The canonical split gives 696 development rows and 174 reserved rows.

All feature analysis below uses development data. Fold training subsequently learns vocabulary, screening thresholds, imputation and scaling.

| Measure | Development rows |
| --- | --- |
| Baseball | 232 |
| Basketball | 232 |
| Soccer | 232 |

Exact duplicate development rows including ID and label 0. Repeated question-only rows after the first occurrence 6. Any normalized missing marker 114. Entirely blank rows 7. Entirely missing after normalization 7.

## Main findings

- Seven development rows were entirely blank. Song absence was the strongest missingness signal, with 55 Baseball, 42 Basketball and 15 Soccer responses absent after normalization. Many were literal no-association markers. Outside song, missingness by field had low marginal mutual information.
- Ease medians were 4, 6 and 7 for Baseball, Basketball and Soccer. Injury ratings also separated Baseball from the other two classes. The largest pairwise Pearson correlation for the numeric and ordinal features was 0.305 (strategy and injury).
- Indoor facilities were selected by 95.3% of Basketball respondents and 21.6% of Baseball respondents. Winter was selected on 57.8% of Basketball rows and under 7% of rows for each other class. Three rare music options were candidates for fold-fitted frequency screening.
- Hotdog mentions appeared in 62.5% of Baseball responses. Orange and green differentiated Basketball and Soccer respectively. The unigram `waka` appeared in 47.8% of Soccer rows. Feeling words showed complementary signal, particularly boredom and excitement. A large share of the distinct word bigrams appeared in only one response in each text field.
- Ticket pricing was strongly right-skewed with a median of 100 and an upper observed value of 10,000 in nominal currency units. Class medians were 50, 150 and 200. The parser rejects rating scales and ambiguous multiple scenarios and retains large finite amounts.

![Development ease and log-price box plots by sport and a missingness heatmap](development_distributions.png)

The plotted log price includes parsed zero amounts. Box plots omit individual outlier points. Missingness in the heatmap counts explicit markers and blanks. Invalid scalar prices are audited separately below. The tables show aggregate development statistics, and class-discriminative terms were screened for publication frequency. Grouped validation compared these candidate encodings. [Preprocessing decisions](PREPROCESSING_DECISIONS.md)

## Missingness by question and class

| Measure | Blank | Markers | Baseball | Basketball | Soccer | Total | MI (nats) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ease | 7 | 0 | 3 | 3 | 1 | 7 | 0.001 |
| strategy | 8 | 0 | 3 | 4 | 1 | 8 | 0.001 |
| injury | 7 | 0 | 3 | 3 | 1 | 7 | 0.001 |
| individual | 8 | 0 | 3 | 4 | 1 | 8 | 0.001 |
| venue | 7 | 0 | 3 | 3 | 1 | 7 | 0.001 |
| season | 7 | 0 | 3 | 3 | 1 | 7 | 0.001 |
| music | 7 | 0 | 3 | 3 | 1 | 7 | 0.001 |
| food | 11 | 4 | 6 | 8 | 1 | 15 | 0.005 |
| colour | 7 | 6 | 7 | 4 | 2 | 13 | 0.002 |
| song | 17 | 95 | 55 | 42 | 15 | 112 | 0.021 |
| feeling | 8 | 0 | 4 | 3 | 1 | 8 | 0.001 |
| price | 7 | 0 | 3 | 3 | 1 | 7 | 0.001 |

Question types in source order are 0–10 numeric ease, three ordinal Likert items, three checkbox questions, four free-text questions and quasi-numeric price. Missingness here refers to absence or an explicit field-specific marker. Unparseable prices are tabulated separately.

Nonblank marker categories with at least three occurrences. These are counts across cells where the value was treated as missing.

| Measure | Count |
| --- | --- |
| i don't know | 8 |
| n/a | 22 |
| na | 5 |
| no idea | 8 |
| no particular song | 9 |
| no song | 3 |
| none | 44 |
| nothing | 3 |

## Numeric and ordinal distributions

| Measure | count | min | 25% | 50% | 75% | max | mean | std | skew | Tukey outliers |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ease | 689.0 | 0.0 | 3.0 | 5.0 | 7.0 | 10.0 | 5.408 | 2.353 | -0.018 | 0 |
| strategy | 688.0 | 1.0 | 3.0 | 4.0 | 4.0 | 5.0 | 3.799 | 0.921 | -0.614 | 6 |
| injury | 689.0 | 1.0 | 3.0 | 4.0 | 4.0 | 5.0 | 3.475 | 1.048 | -0.335 | 19 |
| individual | 688.0 | 1.0 | 2.0 | 4.0 | 4.0 | 5.0 | 3.385 | 1.118 | -0.293 | 0 |
| price | 658.0 | 0.0 | 50.0 | 100.0 | 200.0 | 10000.0 | 247.541 | 668.225 | 10.874 | 89 |

Class-conditional medians and means for observed values.

| Measure | Baseball | Basketball | Soccer |
| --- | --- | --- | --- |
| ease | 4.0 | 6.0 | 7.0 |
| strategy | 4.0 | 4.0 | 4.0 |
| injury | 3.0 | 4.0 | 4.0 |
| individual | 4.0 | 4.0 | 3.0 |
| price | 50.0 | 150.0 | 200.0 |

| Measure | Baseball | Basketball | Soccer |
| --- | --- | --- | --- |
| ease | 4.02 | 6.0 | 6.197 |
| strategy | 3.537 | 3.89 | 3.97 |
| injury | 2.838 | 3.795 | 3.788 |
| individual | 3.707 | 3.57 | 2.883 |
| price | 104.38 | 265.755 | 373.635 |

Likert level counts among observed answers, ordered from strongly disagree (1) to strongly agree (5).

| Measure | 1.0 | 2.0 | 3.0 | 4.0 | 5.0 |
| --- | --- | --- | --- | --- | --- |
| strategy | 6 | 67 | 137 | 327 | 151 |
| injury | 19 | 123 | 171 | 264 | 112 |
| individual | 31 | 143 | 156 | 246 | 112 |

Pearson and Spearman correlations on pairwise available values.

**Pearson**

| Measure | ease | strategy | injury | individual | price |
| --- | --- | --- | --- | --- | --- |
| ease | 1.0 | 0.057 | 0.14 | -0.065 | 0.08 |
| strategy | 0.057 | 1.0 | 0.305 | -0.195 | 0.144 |
| injury | 0.14 | 0.305 | 1.0 | -0.09 | 0.15 |
| individual | -0.065 | -0.195 | -0.09 | 1.0 | -0.042 |
| price | 0.08 | 0.144 | 0.15 | -0.042 | 1.0 |

**Spearman**

| Measure | ease | strategy | injury | individual | price |
| --- | --- | --- | --- | --- | --- |
| ease | 1.0 | 0.049 | 0.146 | -0.065 | 0.181 |
| strategy | 0.049 | 1.0 | 0.311 | -0.208 | 0.252 |
| injury | 0.146 | 0.311 | 1.0 | -0.103 | 0.272 |
| individual | -0.065 | -0.208 | -0.103 | 1.0 | -0.081 |
| price | 0.181 | 0.252 | 0.272 | -0.081 | 1.0 |

Exploratory signal among observed answers. MI uses quintile bins for ease and log1p(price), and the original levels for Likert. The standardized class gap is the range of class means divided by the square root of mean within-class variance.

| Measure | MI (nats) | Standardized gap |
| --- | --- | --- |
| ease | 0.099 | 1.017 |
| strategy | 0.043 | 0.479 |
| injury | 0.102 | 1.008 |
| individual | 0.059 | 0.778 |
| price | 0.083 | 0.551 |

Raw ease responses within range with a fractional value 2. Nonblank invalid ease/Likert responses 0.

## Checkbox vocabulary and selection rates

Rates include blank responses in the denominator.

### Venue

| Measure | Count | Baseball | Basketball | Soccer | Overall | MI (nats) |
| --- | --- | --- | --- | --- | --- | --- |
| at home or nearby | 279 | 0.125 | 0.625 | 0.453 | 0.401 | 0.098 |
| community recreation facility | 488 | 0.487 | 0.866 | 0.75 | 0.701 | 0.06 |
| indoor facility | 416 | 0.216 | 0.953 | 0.625 | 0.598 | 0.216 |
| others | 70 | 0.043 | 0.108 | 0.151 | 0.101 | 0.012 |
| outdoor public space | 622 | 0.866 | 0.875 | 0.94 | 0.894 | 0.006 |
| private sports facility | 472 | 0.539 | 0.819 | 0.677 | 0.678 | 0.031 |
| school or university facility | 591 | 0.741 | 0.931 | 0.875 | 0.849 | 0.024 |

Separator variants 0. Exact duplicate or complementary pairs 0. Options outside 5–95% prevalence 0.

### Season

| Measure | Count | Baseball | Basketball | Soccer | Overall | MI (nats) |
| --- | --- | --- | --- | --- | --- | --- |
| fall | 522 | 0.707 | 0.871 | 0.672 | 0.75 | 0.022 |
| spring | 528 | 0.741 | 0.832 | 0.703 | 0.759 | 0.008 |
| summer | 633 | 0.909 | 0.918 | 0.901 | 0.909 | 0.0 |
| winter | 162 | 0.052 | 0.578 | 0.069 | 0.233 | 0.164 |

Separator variants 0. Exact duplicate or complementary pairs 0. Options outside 5–95% prevalence 0.

### Music

| Measure | Count | Baseball | Basketball | Soccer | Overall | MI (nats) |
| --- | --- | --- | --- | --- | --- | --- |
| classical or jazz | 22 | 0.065 | 0.017 | 0.013 | 0.032 | 0.008 |
| country | 86 | 0.302 | 0.026 | 0.043 | 0.124 | 0.071 |
| electronic or dance | 153 | 0.129 | 0.172 | 0.358 | 0.22 | 0.028 |
| folk or traditional | 33 | 0.091 | 0.017 | 0.034 | 0.047 | 0.011 |
| hip-hop or rap | 342 | 0.25 | 0.823 | 0.401 | 0.491 | 0.126 |
| latin | 106 | 0.052 | 0.004 | 0.401 | 0.152 | 0.125 |
| no particular type | 138 | 0.315 | 0.095 | 0.185 | 0.198 | 0.026 |
| other | 19 | 0.026 | 0.034 | 0.022 | 0.027 | 0.001 |
| pop | 285 | 0.345 | 0.483 | 0.401 | 0.409 | 0.007 |
| rock | 165 | 0.224 | 0.259 | 0.228 | 0.237 | 0.001 |

Separator variants 0. Exact duplicate or complementary pairs 0. Options outside 5–95% prevalence 3.

## Free-text profiles

Document frequencies use normalized terms. Public tables show terms occurring in at least ten development responses. Class rates use all class rows.

### Food

**Frequent or class-associated 1-grams**

| Measure | Count | Baseball | Basketball | Soccer | MI (nats) |
| --- | --- | --- | --- | --- | --- |
| hotdog | 233 | 0.625 | 0.181 | 0.198 | 0.093 |
| beer | 223 | 0.31 | 0.164 | 0.487 | 0.041 |
| peanuts | 30 | 0.116 | 0.004 | 0.009 | 0.032 |
| wings | 63 | 0.013 | 0.177 | 0.082 | 0.031 |
| pizza | 92 | 0.039 | 0.198 | 0.159 | 0.024 |
| popcorn | 89 | 0.151 | 0.168 | 0.065 | 0.01 |
| and | 201 | 0.284 | 0.25 | 0.332 | 0.003 |
| fries | 91 | 0.108 | 0.155 | 0.129 | 0.002 |

**Frequent or class-associated 2-grams**

| Measure | Count | Baseball | Basketball | Soccer | MI (nats) |
| --- | --- | --- | --- | --- | --- |
| hotdog and | 35 | 0.108 | 0.017 | 0.026 | 0.016 |
| chicken wings | 36 | 0.009 | 0.099 | 0.047 | 0.016 |
| coca cola | 18 | 0.009 | 0.004 | 0.065 | 0.014 |
| hotdog popcorn | 15 | 0.047 | 0.017 | 0.0 | 0.011 |
| hotdog peanuts | 10 | 0.039 | 0.004 | 0.0 | 0.011 |
| beer and | 26 | 0.052 | 0.013 | 0.047 | 0.005 |
| and beer | 30 | 0.056 | 0.026 | 0.047 | 0.002 |
| fried chicken | 30 | 0.03 | 0.043 | 0.056 | 0.001 |
| soft drinks | 34 | 0.043 | 0.039 | 0.065 | 0.001 |

| Measure | Value |
| --- | --- |
| 1-gram vocabulary | 470.0 |
| 1-grams in one response | 286.0 |
| 2-gram vocabulary | 1187.0 |
| 2-grams in one response | 890.0 |
| Distinct raw answers | 524.0 |
| Distinct normalized answers | 484.0 |
| Mean tokens | 4.345 |
| Median tokens | 3.0 |
| 90th percentile tokens | 9.0 |
| Max tokens | 55.0 |
| Comma/slash responses | 325.0 |

### Colour

**Frequent or class-associated 1-grams**

| Measure | Count | Baseball | Basketball | Soccer | MI (nats) |
| --- | --- | --- | --- | --- | --- |
| orange | 128 | 0.009 | 0.534 | 0.009 | 0.214 |
| green | 131 | 0.043 | 0.0 | 0.522 | 0.194 |
| blue | 168 | 0.504 | 0.026 | 0.194 | 0.118 |
| white | 109 | 0.272 | 0.009 | 0.19 | 0.061 |
| black | 47 | 0.004 | 0.086 | 0.112 | 0.023 |
| and | 47 | 0.026 | 0.052 | 0.125 | 0.014 |
| red | 152 | 0.138 | 0.297 | 0.22 | 0.013 |

**Frequent or class-associated 2-grams**

| Measure | Count | Baseball | Basketball | Soccer | MI (nats) |
| --- | --- | --- | --- | --- | --- |
| and white | 19 | 0.009 | 0.0 | 0.073 | 0.021 |
| black and | 13 | 0.0 | 0.009 | 0.047 | 0.013 |
| red and | 14 | 0.009 | 0.022 | 0.03 | 0.002 |
| of the | 14 | 0.017 | 0.026 | 0.017 | 0.0 |

| Measure | Value |
| --- | --- |
| 1-gram vocabulary | 142.0 |
| 1-grams in one response | 71.0 |
| 2-gram vocabulary | 303.0 |
| 2-grams in one response | 221.0 |
| Distinct raw answers | 170.0 |
| Distinct normalized answers | 141.0 |
| Mean tokens | 1.788 |
| Median tokens | 1.0 |
| 90th percentile tokens | 3.0 |
| Max tokens | 57.0 |
| Comma/slash responses | 72.0 |

### Song

**Frequent or class-associated 1-grams**

| Measure | Count | Baseball | Basketball | Soccer | MI (nats) |
| --- | --- | --- | --- | --- | --- |
| waka | 111 | 0.0 | 0.0 | 0.478 | 0.208 |
| take | 66 | 0.284 | 0.0 | 0.0 | 0.115 |
| out | 62 | 0.267 | 0.0 | 0.0 | 0.107 |
| shakira | 57 | 0.0 | 0.0 | 0.246 | 0.098 |
| ball | 61 | 0.259 | 0.004 | 0.0 | 0.097 |
| to | 69 | 0.28 | 0.017 | 0.0 | 0.096 |
| me | 71 | 0.284 | 0.004 | 0.017 | 0.092 |
| the | 105 | 0.31 | 0.103 | 0.039 | 0.052 |
| by | 116 | 0.103 | 0.185 | 0.211 | 0.008 |

**Frequent or class-associated 2-grams**

| Measure | Count | Baseball | Basketball | Soccer | MI (nats) |
| --- | --- | --- | --- | --- | --- |
| waka waka | 109 | 0.0 | 0.0 | 0.47 | 0.204 |
| take me | 66 | 0.284 | 0.0 | 0.0 | 0.115 |
| to the | 64 | 0.276 | 0.0 | 0.0 | 0.111 |
| me out | 62 | 0.267 | 0.0 | 0.0 | 0.107 |
| out to | 62 | 0.267 | 0.0 | 0.0 | 0.107 |
| the ball | 60 | 0.259 | 0.0 | 0.0 | 0.103 |

| Measure | Value |
| --- | --- |
| 1-gram vocabulary | 594.0 |
| 1-grams in one response | 376.0 |
| 2-gram vocabulary | 760.0 |
| 2-grams in one response | 580.0 |
| Distinct raw answers | 433.0 |
| Distinct normalized answers | 379.0 |
| Mean tokens | 4.204 |
| Median tokens | 4.0 |
| 90th percentile tokens | 7.0 |
| Max tokens | 19.0 |
| Comma/slash responses | 37.0 |

### Feeling

**Frequent or class-associated 1-grams**

| Measure | Count | Baseball | Basketball | Soccer | MI (nats) |
| --- | --- | --- | --- | --- | --- |
| excited | 203 | 0.086 | 0.366 | 0.422 | 0.06 |
| bored | 96 | 0.259 | 0.06 | 0.095 | 0.03 |
| relaxed | 20 | 0.082 | 0.004 | 0.0 | 0.027 |
| fast | 12 | 0.0 | 0.052 | 0.0 | 0.019 |
| confused | 18 | 0.06 | 0.013 | 0.004 | 0.012 |
| and | 106 | 0.108 | 0.147 | 0.203 | 0.006 |
| of | 40 | 0.06 | 0.039 | 0.073 | 0.002 |
| i | 72 | 0.116 | 0.078 | 0.116 | 0.002 |
| the | 66 | 0.099 | 0.082 | 0.103 | 0.001 |

**Frequent or class-associated 2-grams**

| Measure | Count | Baseball | Basketball | Soccer | MI (nats) |
| --- | --- | --- | --- | --- | --- |
| excited and | 27 | 0.004 | 0.034 | 0.078 | 0.014 |
| this sport | 11 | 0.026 | 0.004 | 0.017 | 0.003 |
| of the | 13 | 0.017 | 0.009 | 0.03 | 0.002 |
| don't watch | 10 | 0.022 | 0.013 | 0.009 | 0.001 |
| the game | 16 | 0.022 | 0.03 | 0.017 | 0.001 |
| i don't | 22 | 0.034 | 0.026 | 0.034 | 0.0 |
| i feel | 23 | 0.03 | 0.03 | 0.039 | 0.0 |

| Measure | Value |
| --- | --- |
| 1-gram vocabulary | 656.0 |
| 1-grams in one response | 363.0 |
| 2-gram vocabulary | 1604.0 |
| 2-grams in one response | 1317.0 |
| Distinct raw answers | 418.0 |
| Distinct normalized answers | 375.0 |
| Mean tokens | 4.34 |
| Median tokens | 1.0 |
| 90th percentile tokens | 11.0 |
| Max tokens | 77.0 |
| Comma/slash responses | 151.0 |

## Ticket-price parser audit

| price | Baseball | Basketball | Soccer | Total |
| --- | --- | --- | --- | --- |
| ambiguous_text | 6 | 6 | 6 | 18 |
| conditional_amounts | 1 | 1 | 5 | 7 |
| currency | 117 | 119 | 128 | 364 |
| explicit_zero | 11 | 7 | 10 | 28 |
| missing | 3 | 3 | 1 | 7 |
| non_price_number | 1 | 1 | 1 | 3 |
| number | 80 | 76 | 67 | 223 |
| number_words | 1 | 2 | 1 | 4 |
| range | 11 | 15 | 11 | 37 |
| reversed_range | 1 | 1 | 1 | 3 |
| thousands_suffix | 0 | 1 | 1 | 2 |

Coverage 658/696 (94.5%), including 79 zero amounts. Upper price quantiles at 95% and 99% are 1000.00 and 2000.00.
