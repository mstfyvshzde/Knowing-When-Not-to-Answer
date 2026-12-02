# Knowing When Not to Answer

## Abstract

Selective question answering allows a system to abstain from predictions that
are likely to be incorrect. This study tests whether semantic or
answer-support verification signals improve selective ranking over a strong
confidence baseline in extractive question answering.

Experiments use SQuAD v2 with the pretrained
`deepset/roberta-base-squad2` QA model. The original validation data is divided
into separate calibration and held-out test partitions with a deterministic
50/50 stratified split. Temperature scaling and auxiliary fusion-weight tuning
use calibration data only; their resulting parameters are frozen before final
held-out evaluation.

Five ranking methods are compared on deterministic nested held-out subsets up
to 3,000 examples. The primary metric is Area Under the Risk-Coverage Curve
(AURC), where lower values indicate better selective ranking.

At N=3,000, confidence only achieves the best AURC (`0.292379`). Adding the
answer-support/self-verifier through fixed equal-weight geometric fusion
increases AURC to `0.309120`, while adding question-aware semantic verification
increases it to `0.339417`. The verifier-only methods perform worse still.

Confidence only is also best at N=500, 1,000, and 2,000. At the smallest
N=200 subset, confidence + self-verifier is slightly better.

Paired bootstrap analysis with 5,000 resamples yields positive Delta AURC
confidence intervals for all four alternatives relative to confidence only at
N=3,000.

The result is a negative but informative finding: in this controlled setting,
the evaluated verification signals are diagnostically related to correctness
but do not improve global selective ranking over the confidence baseline.

## 1. Research Question

The study asks:

> Does adding semantic or answer-support verification improve selective QA
> ranking over a strong confidence baseline?

The claim is deliberately narrow.

The study evaluates selective ranking in one pretrained extractive QA setting.
It does not claim a general result about large language model reliability,
hallucination, factuality, safety, or high-stakes deployment.

## 2. Related Work

Selective classification studies the trade-off between prediction coverage and
risk when a model is allowed to reject uncertain predictions
(Geifman & El-Yaniv, 2017).

Confidence calibration addresses whether predictive confidence corresponds to
empirical correctness. Temperature scaling is a simple post-hoc calibration
method for neural networks (Guo et al., 2017).

SQuAD v2 extends extractive question answering with adversarially written
unanswerable questions, requiring systems to recognize when an answer is not
supported by the supplied context (Rajpurkar et al., 2018).

Selective question answering has also been studied under domain shift, where
abstention policies can be evaluated by how much coverage they retain at a
desired accuracy level (Kamath et al., 2020).

This study does not claim novelty for abstention, calibration, or selective QA
themselves.

Its narrower contribution is a controlled held-out comparison of confidence,
question-aware semantic verification, and answer-support verification under the
same extractive-QA candidates, correctness definition, and evaluation protocol.

## 3. Experimental Setup

### 3.1 Dataset and Split

Experiments use SQuAD v2 (Rajpurkar et al., 2018).

The original validation set is divided into separate calibration and held-out
test partitions using a deterministic:

```text
50/50 stratified split
seed = 17
```

Stratification preserves answerability proportions.

Calibration data is used for parameter-selection procedures performed before
final held-out evaluation, including:

- temperature scaling;
- calibration diagnostics;
- auxiliary fusion-weight tuning.

Held-out test labels are not used to fit these parameters or revise verifier
rules.

### 3.2 QA Backbone

The extractive QA backbone is:

```text
deepset/roberta-base-squad2
```

The final ranking experiment does not fine-tune this model.

The primary selective-ranking comparison uses forced-answer QA candidates.

Each ranking method therefore evaluates a different score over the same
underlying QA predictions rather than generating a different set of answers.

### 3.3 Canonical Correctness

The final forced-answer evaluation uses the canonical correctness
implementation:

```text
src.calibration/calibration_metrics.is_prediction_correct
```

For answerable examples, a prediction is correct when its normalized text
exactly matches at least one normalized reference answer.

For unanswerable examples, a forced-answer candidate is treated as incorrect.

This explicit rule prevents punctuation-only forced answers that normalize to
empty text from being misinterpreted as successful abstentions.

On the final 3,000-example held-out prediction set:

```text
correct   = 1267
incorrect = 1733
accuracy  = 0.422333
```

All five primary ranking methods share this same full-coverage accuracy.

### 3.4 Confidence

Confidence is derived from the QA model's answer-vs-null logit margin.

For a selected answer span:

```text
answer score = start logit + end logit
null score   = CLS start logit + CLS end logit
margin       = answer score - null score
```

Uncalibrated confidence is:

```text
sigmoid(margin)
```

### 3.5 Temperature Scaling

Temperature scaling is fitted on the calibration partition only
(Guo et al., 2017).

The calibrated confidence is:

```text
sigmoid(margin / T)
```

The fitted temperature is:

```text
T = 4.60453865752246
```

Calibration negative log-likelihood changes from:

```text
before scaling: 0.966913
after scaling:  0.412469
```

The fitted temperature is frozen before application to held-out predictions.

Because division by a positive temperature followed by the sigmoid function is
monotonic, temperature scaling does not change the confidence-only ordering.

It improves the probability scale rather than the confidence-only AURC.

### 3.6 Question-Aware Semantic Verification

Question-aware semantic verification first converts each question-answer pair
into a declarative claim using:

```text
domenicrosati/QA2D-t5-base
```

The generated claim is then evaluated against the context using:

```text
FacebookAI/roberta-large-mnli
```

Claims undergo structural validation before NLI scoring.

A structurally invalid claim receives semantic ranking score:

```text
0.0
```

The principal ranking signal is the entailment probability.

### 3.7 Answer-Support / Self-Verification

The second verifier directly evaluates whether the predicted answer is
supported by its context.

It also uses:

```text
FacebookAI/roberta-large-mnli
```

Its raw verifier score lies in:

```text
[-1, 1]
```

and is transformed to the common ranking range:

```text
normalized_self_score =
    (raw_self_score + 1) / 2
```

The verifier also emits diagnostic labels:

```text
SUPPORTED
UNCERTAIN
REJECTED
```

### 3.8 Shared NLI Backbone

The question-aware verifier and the answer-support/self-verifier are distinct
verification paths, but both use the same RoBERTa-large-MNLI backbone.

They should therefore be interpreted as separate verification signals rather
than independent verifier models.

## 4. Compared Ranking Methods

Five primary ranking methods are evaluated:

1. Confidence only
2. Question-aware semantic V2
3. Confidence + question-aware semantic V2
4. Self-verifier only
5. Confidence + self-verifier

The two combined methods use the predefined equal-weight geometric mean:

```text
combined_score =
    sqrt(score_a * score_b)
```

These primary fusion rules are not tuned on held-out test labels.

### Auxiliary Fusion-Weight Analysis

A separate calibration-only experiment evaluates:

```text
score =
    confidence^alpha
    * verifier_score^(1 - alpha)
```

for:

```text
alpha = 0.00, 0.01, ..., 1.00
```

Calibration AURC is used as the selection objective.

For both verifier combinations, the selected weight is:

```text
alpha = 1.00
```

which corresponds to the confidence-only endpoint.

This auxiliary result is consistent with the held-out observation that the
evaluated verifier signals do not improve the global ranking.

The primary reported fusion comparisons nevertheless retain the predefined
equal-weight rules.

## 5. Evaluation Protocol

The final held-out evaluation uses:

```text
N = 3000
```

examples.

A single deterministic ordering using seed `17` defines nested subsets:

```text
200 < 500 < 1000 < 2000 < 3000
```

Every larger subset extends the same ordering.

Predictions are ranked by descending score.

Score ties are resolved deterministically using the original evaluation index:

```text
higher score first
then smaller original index
```

### Risk and Coverage

Coverage is:

```text
answered examples / total examples
```

Selective risk is:

```text
incorrect answered examples / answered examples
```

Selective accuracy is:

```text
correct answered examples / answered examples
```

### AURC

The primary metric is Area Under the Risk-Coverage Curve.

The repository computes AURC over the complete discrete ranking by averaging
risk across all non-empty prefixes.

Lower AURC indicates better global selective ranking.

Normalized AURC and matched-coverage accuracy and risk are reported as
complementary metrics.

## 6. Results

### 6.1 Final N=3,000 Comparison

Final held-out forced-answer accuracy is:

```text
0.422333
```

The five ranking methods produce:

| Method | AURC | Normalized AURC |
|---|---:|---:|
| Confidence only | **0.292379** | **0.216109** |
| Confidence + self-verifier | 0.309120 | 0.262110 |
| Confidence + question-aware semantic V2 | 0.339417 | 0.345358 |
| Question-aware semantic V2 | 0.394644 | 0.497105 |
| Self-verifier only | 0.433892 | 0.604947 |

Confidence only therefore provides the strongest complete held-out ranking at
N=3,000.

### 6.2 Sample-Size Behavior

The nested sample-size analysis shows that confidence only has the lowest AURC
at:

```text
N = 500
N = 1000
N = 2000
N = 3000
```

The smallest subset is an exception.

At N=200:

```text
Confidence + self-verifier AURC = 0.284548
Confidence-only AURC            = 0.292532
```

The supported claim is therefore not that confidence is best at every sample
size.

Rather, confidence only is best from N=500 onward in the evaluated nested
subsets and is best in the final N=3,000 comparison.

### 6.3 Local Operating-Point Reversal

Global AURC and performance at a specific coverage level need not agree.

At approximately 20% coverage in the N=3,000 evaluation:

```text
Confidence + QA semantic V2 risk ~= 0.1450
Confidence-only risk              ~= 0.1467
```

The semantic fusion is slightly better at this local operating point.

This small reversal does not change the complete AURC ordering.

It illustrates why both risk-coverage curves and global ranking metrics are
useful.

## 7. Statistical Uncertainty

The final comparison uses:

```text
paired bootstrap resamples = 5000
bootstrap seed             = 17
evaluation-order seed      = 17
confidence interval        = 95% percentile
```

The same bootstrap resamples are applied across methods.

For every non-baseline method:

```text
Delta AURC =
    method AURC
    - confidence-only AURC
```

Because lower AURC is better, a positive Delta AURC favors confidence only.

| Method | Delta AURC | 95% CI |
|---|---:|---:|
| Confidence + self-verifier | +0.016741 | [0.008561, 0.024773] |
| Confidence + question-aware semantic V2 | +0.047038 | [0.036312, 0.057263] |
| Question-aware semantic V2 | +0.102265 | [0.086357, 0.118286] |
| Self-verifier only | +0.141513 | [0.124280, 0.159087] |

All four paired confidence intervals remain above zero in the final N=3,000
evaluation.

This supports the stability of the confidence-only advantage under paired
resampling of this held-out test set.

It is not a claim of universal statistical superiority across datasets,
backbones, verifier architectures, or evaluation settings.

## 8. Error Analysis

The canonical final error analysis uses the same correctness implementation as
the final ranking evaluator.

The 3,000-example prediction set contains:

```text
1267 correct
1733 incorrect
```

### 8.1 Question-Aware NLI Labels

The question-aware verifier produces:

| Label | Count | Correct | Incorrect | Accuracy |
|---|---:|---:|---:|---:|
| `ENTAILMENT` | 1,622 | 936 | 686 | 0.5771 |
| `CONTRADICTION` | 713 | 54 | 659 | 0.0757 |
| `NEUTRAL` | 332 | 133 | 199 | 0.4006 |
| `INVALID_CLAIM` | 333 | 144 | 189 | 0.4324 |

The labels are diagnostically informative.

For example, entailment-labeled predictions are substantially more accurate
than contradiction-labeled predictions.

However, semantic support does not equal QA correctness.

Among the 1,622 entailment-labeled examples:

```text
686 are incorrect
```

At entailment probability at least `0.8`:

```text
464 incorrect predictions remain
```

The opposite error also occurs.

Among correct predictions:

```text
273 have entailment probability <= 0.2
```

The question-aware score can therefore both retain incorrect candidates at high
scores and push some correct candidates downward.

### 8.2 Claim Validity

Question-aware claim generation produces:

```text
2667 valid claims
333 invalid claims
```

The invalid-claim examples contain:

```text
144 correct
189 incorrect
```

Invalid claim generation is therefore not equivalent to QA incorrectness.

The most frequent structural-validation reason is:

```text
ANSWER_NOT_PRESERVED = 309
```

Validation reasons are not mutually exclusive.

Because invalid claims receive semantic score `0.0`, claim-generation failure
can downrank a correct QA candidate independently of its answer correctness.

### 8.3 Answer-Support / Self-Verifier Labels

The self-verifier produces:

| Label | Count | Correct | Incorrect | Accuracy |
|---|---:|---:|---:|---:|
| `SUPPORTED` | 886 | 542 | 344 | 0.6117 |
| `UNCERTAIN` | 1,791 | 711 | 1,080 | 0.3970 |
| `REJECTED` | 323 | 14 | 309 | 0.0433 |

These categories are also related to correctness.

Nevertheless:

```text
344 incorrect predictions are SUPPORTED
711 correct predictions are UNCERTAIN
14 correct predictions are REJECTED
```

The overlap between correct and incorrect examples limits how effectively the
verifier score can improve the complete global ranking.

## 9. Rank-Ordering Diagnostics

A verifier can be useful as a classifier or diagnostic signal without
improving selective ranking.

AURC depends on the relative ordering of predictions across the complete
coverage range.

The final analysis therefore includes tie-aware comparisons of
correct-incorrect prediction pairs.

For confidence + question-aware semantic V2, relative to confidence only:

```text
strict beneficial reorderings = 75,651
strict harmful reorderings    = 319,327
net strict change             = -243,676
```

For confidence + self-verifier:

```text
strict beneficial reorderings = 58,960
strict harmful reorderings    = 105,093
net strict change             = -46,133
```

These diagnostics do not establish a causal explanation by themselves.

However, they show directly that both verifier-based fusions introduce
beneficial changes while also introducing a larger number of harmful strict
correct-incorrect reorderings.

That pattern is consistent with their higher final AURC values.

## 10. Discussion

The central result is negative but methodologically useful.

A verification signal can contain substantial information about correctness
without improving the complete risk-coverage ordering.

The question-aware verifier and the answer-support verifier both distinguish
some relatively strong and weak groups.

However, their scores also create ranking errors.

When combined with confidence using the predefined geometric-mean rule, these
errors outweigh the beneficial reorderings in the final global comparison.

### 10.1 Baseline Strength

The result emphasizes the importance of comparing additional verification
methods against a strong confidence baseline.

A verifier should not be considered beneficial merely because its outputs
correlate with correctness or identify some errors.

For selective prediction, the relevant question is whether its score improves
the ordering of correct and incorrect examples across the coverage range of
interest.

### 10.2 Calibration Is Not Ranking Improvement

Temperature scaling substantially improves probability calibration, but its
transformation is monotonic.

The strong confidence-only AURC therefore does not arise because temperature
scaling reorders the test predictions.

The underlying answer-vs-null margin already supplies the ranking.

Calibration provides a better probability scale and a common scale for later
fusion.

### 10.3 Fusion

The primary experiment uses fixed equal-weight geometric fusion.

A learned or nonlinear fusion strategy could behave differently.

However, the calibration-only fusion-weight search provides an additional
diagnostic result: for both verifier combinations, the selected endpoint is
confidence only.

Thus the current evidence does not indicate that simply changing the linear
weight within this weighted-geometric family recovers a verifier advantage.

### 10.4 Local Versus Global Utility

The verifier signals may still be useful outside the global AURC objective.

For example, a verifier could potentially help:

- at a particular coverage target;
- as an error-analysis signal;
- in a different routing policy;
- with a different verifier architecture;
- with a different score-fusion mechanism.

Those questions are distinct from whether the evaluated scores improve the
complete global ranking studied here.

## 11. Native No-Answer Baseline

The repository separately evaluates the pretrained QA model with its native
unanswerable-question behavior enabled.

This baseline is conceptually different from the five primary methods.

The primary comparison asks:

> How well do different scores rank the same forced-answer QA candidates?

The native baseline instead asks:

> How well does the pretrained QA model's own answer/no-answer behavior perform?

The native baseline is therefore retained as a separate contextual evaluation
rather than mixed into the five-method forced-answer AURC table.

## 12. Limitations

The study has several important limitations.

First, it evaluates one benchmark:

```text
SQuAD v2
```

Second, it uses one pretrained extractive QA backbone:

```text
deepset/roberta-base-squad2
```

Third, both verification paths share the same NLI backbone:

```text
FacebookAI/roberta-large-mnli
```

Their results therefore do not constitute independent verifier replication.

Fourth, the question-aware verifier depends on an additional QA-to-declarative
generation stage, introducing claim-generation and claim-validation failure
modes.

Fifth, the primary combined methods use a predefined equal-weight geometric
mean rather than a learned nonlinear fusion model.

Sixth, the final protocol uses one deterministic dataset partition and one
evaluation ordering.

Finally, paired bootstrap intervals quantify uncertainty conditional on the
observed held-out sample.

These limitations prevent the result from being generalized to all QA systems,
verification methods, datasets, or broader notions of model reliability.

## 13. Reproducibility

The reference environment uses Python `3.12.13`.

Exact package versions are recorded in:

```text
requirements-lock.txt
```

Supported dependency ranges are recorded in:

```text
requirements.txt
```

The canonical experiment pipeline can be executed with:

```bash
DEVICE=cpu LIMIT=3000 bash scripts/run_all_experiments.sh
```

The broader repository reproduction workflow is:

```bash
DEVICE=cpu LIMIT=3000 bash scripts/reproduce_results.sh
```

Canonical final error analysis can be regenerated from the retained prediction
file using:

```bash
python -m src.analysis.generate_final_error_analysis
```

Final lightweight evaluation artifacts are retained under:

```text
outputs/evaluation/final_sample_size_comparison/
```

with additional compact analysis artifacts retained under the corresponding
`outputs/tables/` and `outputs/analysis/` locations.

## 14. Conclusion

Adding semantic or answer-support verification signals does not necessarily
improve selective QA ranking over a strong confidence baseline.

In this SQuAD v2 extractive-QA experiment, confidence only achieves the best
global AURC at N=500, 1,000, 2,000, and 3,000.

The smallest N=200 subset is an exception, where confidence + self-verifier is
slightly better.

At the final N=3,000 evaluation, all four verifier-only or fixed-fusion
alternatives have higher AURC than confidence only, and all four paired
bootstrap Delta AURC 95% confidence intervals remain above zero.

The error and rank analyses show why this negative result is plausible:
verification signals can distinguish some useful correctness patterns while
still introducing enough harmful reorderings to worsen the complete
risk-coverage ranking.

The broader methodological lesson is therefore not that verification is
useless.

It is that verification complexity should be evaluated according to whether it
improves the downstream selective objective, rather than merely whether the
verification signal appears informative on individual examples.

## 15. References

- Geifman, Y., & El-Yaniv, R. (2017). Selective Classification for Deep Neural
  Networks. Advances in Neural Information Processing Systems 30.

- Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On Calibration of
  Modern Neural Networks. Proceedings of the 34th International Conference on
  Machine Learning, PMLR 70, 1321-1330.

- Kamath, A., Jia, R., & Liang, P. (2020). Selective Question Answering under
  Domain Shift. Proceedings of the 58th Annual Meeting of the Association for
  Computational Linguistics, 5684-5696.

- Rajpurkar, P., Jia, R., & Liang, P. (2018). Know What You Don't Know:
  Unanswerable Questions for SQuAD. Proceedings of the 56th Annual Meeting of
  the Association for Computational Linguistics (Volume 2: Short Papers),
  784-789.