# Multilayer perceptron findings

## Model and protocol

The development EDA found class-dependent venue, season, music, colour, emotion and price responses. Indoor facilities and winter were associated with Basketball, while individual vocabulary terms and the distribution of ticket prices separated other classes. An MLP can learn nonlinear combinations of these heterogeneous signals, such as a venue option paired with a seasonal or textual cue. The survey has only 232 development respondents, so we checked whether larger networks gained validation performance or mainly increased fitting capacity. [Independent EDA](../../docs/EDA_FINDINGS.md)

For a fold, the input is a vector $x$ of dimension $d$, produced by fitting the shared survey encoder exclusively on its training respondents. Let $h_0=x$. Each hidden layer computes $h_\ell=\max(0,h_{\ell-1}W_\ell+b_\ell)$. The final affine layer emits three logits $z=h_L W_{L+1}+b_{L+1}$. The softmax output is $p_k=\exp(z_k)/\sum_j\exp(z_j)$, with columns ordered Baseball, Basketball and Soccer. The predicted sport has the largest probability.

For a minibatch of size $m$, scikit-learn minimizes mean cross-entropy plus an L2 penalty on weights.

$$
\mathcal{L} =
-\frac{1}{m}\sum_i \log p_{i,y_i}
+\frac{\alpha}{2m}\sum_{\ell=1}^{L+1}\lVert W_\ell\rVert_F^2
$$

Backpropagation differentiates the loss through the softmax and ReLU layers. Adam updates the parameters using running first and second moments of minibatch gradients. Reported log loss is the cross-entropy of completed predictions. The plotted training objective includes the penalty and is accumulated during each epoch. With widths $d_0=d,\ldots,d_{L+1}=3$, the number of trainable weights and biases is $\sum_{\ell=1}^{L+1}(d_{\ell-1}+1)d_\ell$.

We used the same five respondent-grouped folds on the canonical 696 development responses. Each validation fold contained all three rows for each of its 46 or 47 respondents. Encoders were reused across network configurations only within the same training fold and preprocessing profile. We used ReLU, Adam with batches of 64 and seed 42 for selection. Early stopping was disabled. We used `tol=0` and set `n_iter_no_change` to the epoch budget, which places training-loss stagnation termination beyond the allowed budget. Preprocessing used question columns only.

## Search

The baseline used one 64-unit layer, default preprocessing, learning rate 0.001, alpha 0.001 and 300 epochs. The initial architecture sweep tested 16, 32, 64, 128 and 256 units, plus 64×32 and 128×64. The top two by mean macro-F1 advanced to the L2 sweep (0.00001, 0.0001, 0.001, 0.01, 0.1). For the strongest alpha at each of those architectures, we compared learning rates 0.0001, 0.001 and 0.01. On the best resulting settings we compared 50, 100, 200, 300 and 500 epochs, then compared default encoding, compact vocabulary, bigrams and TF-IDF. The combined stage checked the strongest alternative encoding with changes in architecture, optimizer settings, L2 and duration. Duplicate configurations were reused.

Macro-F1 weights all three sports equally. Among models within 0.003 of the highest mean, the tie-breaking rule gives priority to fewer parameters, lower sample SD of macro-F1, higher accuracy and then higher macro-F1. The final IDs break any remaining ties. Two further seeds check sensitivity without changing the validation respondents. Fold SDs describe variability and do not provide confidence intervals.

The tuning run recorded **29 configurations** and **165 fold fits**, including 20 extra-seed fits. [Fold results](cv_results.csv) · [Summary](cv_summary.csv)

## Baseline and leading configurations

The baseline validation accuracy was **0.9052 ± 0.0187** and macro-F1 was **0.9051 ± 0.0185**. Validation log loss was 0.3458 ± 0.1164.

| Model | Fold | Features | Trainable parameters |
| --- | --- | --- | --- |
| Baseline | 1 | 448 | 28,931 |
| Baseline | 2 | 433 | 27,971 |
| Baseline | 3 | 454 | 29,315 |
| Baseline | 4 | 444 | 28,675 |
| Baseline | 5 | 443 | 28,611 |
| Selected | 1 | 448 | 65,923 |
| Selected | 2 | 433 | 64,003 |
| Selected | 3 | 454 | 66,691 |
| Selected | 4 | 444 | 65,411 |
| Selected | 5 | 443 | 65,283 |

Five highest seed-42 mean validation macro-F1 scores. Accuracy and macro-F1 are mean ± sample SD.

| Hidden sizes | Alpha | Rate | Epochs | Profile | Val. accuracy | Val. macro-F1 |
| --- | --- | --- | --- | --- | --- | --- |
| 128 × 64 | 0.001 | 0.001 | 300 | tfidf | 0.9225 ± 0.0100 | 0.9221 ± 0.0098 |
| 128 × 64 | 0.001 | 0.001 | 100 | tfidf | 0.9210 ± 0.0151 | 0.9209 ± 0.0149 |
| 256 | 0.001 | 0.001 | 300 | tfidf | 0.9210 ± 0.0166 | 0.9206 ± 0.0168 |
| 128 × 64 | 0.1 | 0.001 | 300 | tfidf | 0.9152 ± 0.0200 | 0.9148 ± 0.0202 |
| 128 × 64 | 0.001 | 0.001 | 300 | default | 0.9138 ± 0.0187 | 0.9137 ± 0.0185 |

Macro-F1 by fold for the five leading configurations at seed 42.

| Configuration | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
| --- | --- | --- | --- | --- | --- |
| h128x64_a0.001_lr0.001_e300_tfidf | 0.9220 | 0.9076 | 0.9274 | 0.9340 | 0.9198 |
| h128x64_a0.001_lr0.001_e100_tfidf | 0.9291 | 0.9078 | 0.9058 | 0.9415 | 0.9203 |
| h256_a0.001_lr0.001_e300_tfidf | 0.9364 | 0.9003 | 0.9274 | 0.9340 | 0.9049 |
| h128x64_a0.1_lr0.001_e300_tfidf | 0.9220 | 0.9071 | 0.9273 | 0.9342 | 0.8835 |
| h128x64_a0.001_lr0.001_e300_default | 0.9220 | 0.8935 | 0.9058 | 0.9415 | 0.9057 |

Mean macro-F1 across the same five folds at each initialization and minibatch shuffling seed.

| Configuration | Seed 42 | Seed 7 | Seed 311 |
| --- | --- | --- | --- |
| h128x64_a0.001_lr0.001_e300_tfidf | 0.9221 | 0.9194 | 0.9224 |
| h128x64_a0.001_lr0.001_e100_tfidf | 0.9209 | 0.9207 | 0.9192 |

## Validation comparisons

### Architecture

The largest two architectures led the default-profile sweep, gaining about 0.7–0.9 percentage points over the 64-unit baseline. All seven reached the same mean training macro-F1 to four decimals. Validation performance did not increase monotonically with width, and differences between most architectures were small relative to fold variability.

![Measured architecture comparison](architecture_comparison.png)

| Hidden sizes | Alpha | Rate | Epochs | Profile | Train macro-F1 | Val. macro-F1 | Val. log loss |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 16 | 0.001 | 0.001 | 300 | default | 0.9943 ± 0.0023 | 0.8995 ± 0.0236 | 0.3421 ± 0.1117 |
| 32 | 0.001 | 0.001 | 300 | default | 0.9943 ± 0.0023 | 0.9052 ± 0.0195 | 0.3288 ± 0.0949 |
| 64 | 0.001 | 0.001 | 300 | default | 0.9943 ± 0.0023 | 0.9051 ± 0.0185 | 0.3458 ± 0.1164 |
| 128 | 0.001 | 0.001 | 300 | default | 0.9943 ± 0.0023 | 0.9020 ± 0.0122 | 0.3411 ± 0.0920 |
| 256 | 0.001 | 0.001 | 300 | default | 0.9943 ± 0.0023 | 0.9122 ± 0.0187 | 0.3153 ± 0.0715 |
| 64 × 32 | 0.001 | 0.001 | 300 | default | 0.9943 ± 0.0023 | 0.9065 ± 0.0174 | 0.4101 ± 0.1025 |
| 128 × 64 | 0.001 | 0.001 | 300 | default | 0.9943 ± 0.0023 | 0.9137 ± 0.0185 | 0.3687 ± 0.1017 |

### L2 regularization

Alpha 0.001 gave the best mean macro-F1 on both tested networks. For 256 units, alpha 0.1 came within 0.0001 of the mean and lowered log loss from 0.3153 to 0.2371. Stronger L2 also improved log loss for 128×64 at a cost in macro-F1. We kept the stated alpha range because the primary metric peaked in its interior.

![Measured l2 regularization comparison](regularization_curve.png)

| Hidden sizes | Alpha | Rate | Epochs | Profile | Train macro-F1 | Val. macro-F1 | Val. log loss |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 128 × 64 | 1e-05 | 0.001 | 300 | default | 0.9943 ± 0.0023 | 0.9092 ± 0.0221 | 0.4137 ± 0.1253 |
| 128 × 64 | 0.0001 | 0.001 | 300 | default | 0.9943 ± 0.0023 | 0.9064 ± 0.0211 | 0.4024 ± 0.1162 |
| 128 × 64 | 0.001 | 0.001 | 300 | default | 0.9943 ± 0.0023 | 0.9137 ± 0.0185 | 0.3687 ± 0.1017 |
| 128 × 64 | 0.01 | 0.001 | 300 | default | 0.9943 ± 0.0023 | 0.9108 ± 0.0179 | 0.3114 ± 0.0619 |
| 128 × 64 | 0.1 | 0.001 | 300 | default | 0.9943 ± 0.0023 | 0.9078 ± 0.0220 | 0.2584 ± 0.0479 |
| 256 | 1e-05 | 0.001 | 300 | default | 0.9943 ± 0.0023 | 0.9067 ± 0.0219 | 0.3529 ± 0.1031 |
| 256 | 0.0001 | 0.001 | 300 | default | 0.9943 ± 0.0023 | 0.9080 ± 0.0185 | 0.3470 ± 0.0941 |
| 256 | 0.001 | 0.001 | 300 | default | 0.9943 ± 0.0023 | 0.9122 ± 0.0187 | 0.3153 ± 0.0715 |
| 256 | 0.01 | 0.001 | 300 | default | 0.9943 ± 0.0023 | 0.9078 ± 0.0209 | 0.2792 ± 0.0599 |
| 256 | 0.1 | 0.001 | 300 | default | 0.9943 ± 0.0023 | 0.9121 ± 0.0141 | 0.2371 ± 0.0508 |

### Learning rate

Rate 0.001 led both architectures on macro-F1. Rate 0.0001 had the lowest log loss for each, while 0.01 had lower macro-F1, higher fold variability and higher log loss. All three rates fit the training labels closely by 300 epochs.

| Hidden sizes | Alpha | Rate | Epochs | Profile | Train macro-F1 | Val. macro-F1 | Val. log loss |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 128 × 64 | 0.001 | 0.0001 | 300 | default | 0.9943 ± 0.0023 | 0.9108 ± 0.0216 | 0.2615 ± 0.0734 |
| 128 × 64 | 0.001 | 0.001 | 300 | default | 0.9943 ± 0.0023 | 0.9137 ± 0.0185 | 0.3687 ± 0.1017 |
| 128 × 64 | 0.001 | 0.01 | 300 | default | 0.9943 ± 0.0023 | 0.9079 ± 0.0267 | 0.4172 ± 0.0934 |
| 256 | 0.001 | 0.0001 | 300 | default | 0.9943 ± 0.0023 | 0.9093 ± 0.0229 | 0.2241 ± 0.0550 |
| 256 | 0.001 | 0.001 | 300 | default | 0.9943 ± 0.0023 | 0.9122 ± 0.0187 | 0.3153 ± 0.0715 |
| 256 | 0.001 | 0.01 | 300 | default | 0.9943 ± 0.0023 | 0.9066 ± 0.0307 | 0.4233 ± 0.1114 |

### Training duration

At 50 epochs the 128×64 model already reached 0.9943 training macro-F1. The default-profile validation log loss rose from 0.2870 at 50 epochs to 0.3798 at 500, even though training log loss decreased. Validation macro-F1 peaked at 300 in this sweep. This is consistent with the model becoming more confident without a reliable improvement in classification.

![Measured training duration comparison](training_duration.png)

| Hidden sizes | Alpha | Rate | Epochs | Profile | Train macro-F1 | Val. macro-F1 | Val. log loss |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 128 × 64 | 0.001 | 0.001 | 50 | default | 0.9943 ± 0.0023 | 0.9091 ± 0.0246 | 0.2870 ± 0.0871 |
| 128 × 64 | 0.001 | 0.001 | 100 | default | 0.9943 ± 0.0023 | 0.9079 ± 0.0185 | 0.3277 ± 0.0962 |
| 128 × 64 | 0.001 | 0.001 | 200 | default | 0.9943 ± 0.0023 | 0.9036 ± 0.0199 | 0.3577 ± 0.1058 |
| 128 × 64 | 0.001 | 0.001 | 300 | default | 0.9943 ± 0.0023 | 0.9137 ± 0.0185 | 0.3687 ± 0.1017 |
| 128 × 64 | 0.001 | 0.001 | 500 | default | 0.9943 ± 0.0023 | 0.9065 ± 0.0180 | 0.3798 ± 0.0940 |

### Preprocessing

TF-IDF improved mean macro-F1 by 0.0084 and reduced fold SD versus the default at the same MLP settings. Compact vocabulary and bigrams both scored below the default. The combined experiments tested TF-IDF at 100 epochs, with the 256-unit model and with stronger L2.

![Measured preprocessing comparison](preprocessing_comparison.png)

| Hidden sizes | Alpha | Rate | Epochs | Profile | Train macro-F1 | Val. macro-F1 | Val. log loss |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 128 × 64 | 0.001 | 0.001 | 300 | default | 0.9943 ± 0.0023 | 0.9137 ± 0.0185 | 0.3687 ± 0.1017 |
| 128 × 64 | 0.001 | 0.001 | 300 | compact | 0.9943 ± 0.0023 | 0.9096 ± 0.0212 | 0.4044 ± 0.1318 |
| 128 × 64 | 0.001 | 0.001 | 300 | bigrams | 0.9943 ± 0.0023 | 0.9094 ± 0.0189 | 0.3412 ± 0.1388 |
| 128 × 64 | 0.001 | 0.001 | 300 | tfidf | 0.9943 ± 0.0023 | 0.9221 ± 0.0098 | 0.3444 ± 0.0837 |

## Selected model and OOF evaluation

Selected the **128×64 ReLU network with TF-IDF, alpha 0.001, learning rate 0.001, and 300 epochs**. It led seed 42, had roughly 65,462 mean parameters versus 114,793 for the 256-unit competitor, and had the lower fold SD among the same-size 100- and 300-epoch variants. Its mean macro-F1 ranged from 0.9194 to 0.9224 across the three seeds. The 100-epoch variant won at seed 7 and had lower seed-42 log loss (0.3066 versus 0.3444), so the evidence for preferring 300 epochs is limited to the stated selection rule. The exact encoder, architecture and optimizer settings are in the selection artifact. [Selected settings](best_config.json)

| Metric | Mean across five validation folds ± SD | Pooled OOF |
| --- | --- | --- |
| Accuracy | 0.9225 ± 0.0100 | 0.9224 |
| Macro-F1 | 0.9221 ± 0.0098 | 0.9221 |
| Log loss | 0.3444 ± 0.0837 | 0.3445 |

Each of the 696 development rows received one OOF probability vector. The fold means give equal weight to folds. The pooled calculations use the full set of held-out predictions together.

| Sport | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| Baseball | 0.9177 | 0.9138 | 0.9158 | 232 |
| Basketball | 0.9218 | 0.9655 | 0.9432 | 232 |
| Soccer | 0.9279 | 0.8879 | 0.9075 | 232 |

![Out-of-fold confusion matrix from all development rows](confusion_matrix.png)

| Actual / Predicted | Baseball | Basketball | Soccer |
| --- | --- | --- | --- |
| Baseball | 212 | 7 | 13 |
| Basketball | 5 | 224 | 3 |
| Soccer | 14 | 12 | 206 |

Soccer had the lowest recall, with 14 Soccer rows predicted Baseball and 12 predicted Basketball. Baseball and Soccer accounted for 27 of the 54 errors in the two directions combined. Basketball had the highest recall, with 224 of its 232 rows recognized. The confusion matrix shows the class-level error pattern. Cultural associations and differences in missingness are plausible contributors to future errors, and these aggregates cannot identify their causes.

## Training and convergence

![Measured training objective by fold for baseline and selected MLP](loss_curve.png)

Mean training accuracy was 0.9943 and training macro-F1 was 0.9943. The mean training–validation macro-F1 gap was 0.0721. Train log loss was 0.0101.

165 of 165 fits completed their requested epochs. All 165 warnings reported the fixed maximum-iteration limit. The training curves show a steep initial decline and a slowly changing objective thereafter. Reaching the budget does not establish convergence or imply that extra epochs would improve validation performance. See the fold CSV for the warning text and elapsed time.

## Limits and disclosure

The pooled accuracy is a preliminary development estimate. The same folds were used to choose settings, which can make this estimate optimistic. Earlier split protocols may have exposed parts of the current reserve. The development search and cross-validation used only the development rows. The instructor test set remains unseen. Class associations for songs, colour and venue may shift between the student and instructor populations. The earlier fixed logistic and forest references reached mean macro-F1 of 0.914 and 0.909 respectively. A team-wide comparison still needs the tuned alternatives.

OpenAI Codex inspected the shared pipeline, implemented and ran the MLP search and evaluation, wrote and ran tests, and prepared this evidence from the measured results.

## Canonical reserved internal test evaluation

The frozen TF-IDF MLP and its fitted encoder were loaded from the deployment artifacts. NumPy inference scored all 174 reserved observations from 58 respondents using the canonical seed-42 split. The artifacts were fitted on the 696 development observations. Model selection was completed before this evaluation. [Aggregate results and artifact hashes](test_results.json)

The model classified **157 of 174 observations correctly**, with **17 errors**.

| Metric | Reserved test | Previous development CV mean ± sample SD | Previous pooled OOF | Test minus CV mean |
| --- | ---: | ---: | ---: | ---: |
| Accuracy | 0.9023 | 0.9225 ± 0.0100 | 0.9224 | −0.0202 |
| Macro-F1 | 0.9024 | 0.9221 ± 0.0098 | 0.9221 | −0.0197 |
| Log loss | 0.6172 | 0.3444 ± 0.0837 | 0.3445 | +0.2728 |

Reserved accuracy was 2.02 percentage points below the previous mean CV accuracy. The higher log loss indicates weaker probability assignments to the true classes on this split. The CV sample SDs describe variation among development folds.

| Sport | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| Baseball | 0.8966 | 0.8966 | 0.8966 | 58 |
| Basketball | 0.8710 | 0.9310 | 0.9000 | 58 |
| Soccer | 0.9444 | 0.8793 | 0.9107 | 58 |

| Actual / Predicted | Baseball | Basketball | Soccer |
| --- | ---: | ---: | ---: |
| Baseball | 52 | 5 | 1 |
| Basketball | 2 | 54 | 2 |
| Soccer | 4 | 3 | 51 |

Earlier project EDA used different splits, so some observations in the canonical internal reserve may have been exposed historically. The official instructor test set remains unseen.
