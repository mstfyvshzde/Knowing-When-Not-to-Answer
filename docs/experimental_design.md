# Experimental Design

## Objective

The final experiments evaluate whether question-aware semantic or
answer-support verification signals improve selective QA ranking over a strong
confidence baseline under a controlled held-out protocol.

The study evaluates post-hoc ranking signals over a fixed set of forced-answer
QA candidates.

## Primary Research Question

> Does adding semantic or answer-support verification improve selective QA
> ranking over confidence alone?

The experimental design is intended to isolate differences in ranking quality
rather than differences in answer generation.

## Compared Methods

Five primary ranking methods are evaluated:

1. **Confidence only**
2. **Question-aware semantic V2**
3. **Confidence + question-aware semantic V2**
4. **Self-verifier only**
5. **Confidence + self-verifier**

The two combined methods use the predefined equal-weight geometric mean:

```text
combined_score =
    sqrt(score_a * score_b)
```

The primary fusion rule is not selected using held-out test labels.

## Controlled Variables

All five primary methods use the same:

- SQuAD v2 dataset partition;
- pretrained extractive QA backbone;
- underlying forced-answer QA predictions;
- correctness definition;
- held-out examples;
- deterministic evaluation ordering;
- score-tie breaking rule;
- evaluation metrics.

The methods differ in the ranking score assigned to each candidate.

This makes the comparison a ranking experiment rather than a comparison of
different answer-generation systems.

## Dataset Partitioning

The original SQuAD v2 validation data is divided into separate calibration and
held-out test partitions.

The split is:

```text
50/50 stratified
seed = 17
```

Stratification preserves answerability proportions.

## Calibration Partition

The calibration partition is used for procedures requiring parameter selection
before final held-out evaluation.

These include:

- temperature-scaling fitting;
- calibration diagnostics;
- auxiliary fusion-weight tuning.

The calibration partition is not part of the final N=3,000 held-out test
evaluation.

## Held-Out Test Partition

The held-out test partition is reserved for final evaluation after parameters
and experimental rules are fixed.

Test labels are not used to:

- fit temperature scaling;
- select fusion weights;
- modify verifier prompts;
- revise structural claim-validation rules;
- select primary fusion formulas;
- choose bootstrap parameters;
- change deterministic sample ordering.

## Canonical Forced-Answer Correctness

Correctness for the five primary methods is implemented by:

```text
src.calibration.calibration_metrics.is_prediction_correct
```

For answerable examples, the normalized prediction must exactly match at least
one normalized reference answer.

For unanswerable examples in the forced-answer experiment, the candidate is
incorrect.

The final N=3,000 candidate set contains:

```text
correct   = 1267
incorrect = 1733
accuracy  = 0.422333
```

All five ranking methods therefore share the same full-coverage accuracy.

## Confidence Signal

Confidence is derived from the QA model's answer-vs-null logit margin.

Temperature scaling is fitted on calibration data only and then frozen.

Because the transformation is monotonic for positive temperature values,
temperature scaling improves the probability scale without changing the
confidence-only ranking order.

## Question-Aware Semantic Verification

The question-aware path converts each question-answer pair into a declarative
claim.

Claim generation uses:

```text
domenicrosati/QA2D-t5-base
```

NLI verification uses:

```text
FacebookAI/roberta-large-mnli
```

Structurally invalid claims receive semantic score:

```text
0.0
```

and are not passed to NLI inference.

## Answer-Support / Self-Verifier

The second verifier evaluates support for the predicted answer using the same
MNLI backbone.

The raw score lies in:

```text
[-1, 1]
```

and is mapped into `[0, 1]`:

```text
normalized_self =
    (raw_self + 1) / 2
```

The two verifier paths are separate signals but not statistically independent
models because they share the same NLI backbone.

## Auxiliary Fusion-Weight Experiment

A separate calibration-only experiment evaluates:

```text
score =
    confidence^alpha
    * verifier_score^(1 - alpha)
```

over:

```text
alpha = 0.00, 0.01, ..., 1.00
```

Calibration AURC is the selection objective.

The deterministic tie rule favors the larger confidence weight when objective
values are equal.

For both verifier combinations, calibration-only tuning selects:

```text
alpha = 1.00
```

corresponding to confidence only.

This auxiliary experiment does not replace the predefined equal-weight primary
comparisons.

## Final Sample-Size Design

The held-out evaluation uses a single deterministic seed-17 ordering.

Nested subsets are defined as:

```text
200 < 500 < 1000 < 2000 < 3000
```

Each larger subset contains every example from the smaller subsets.

The subsets are not independently resampled.

## Deterministic Ranking

Candidates are ranked by score in descending order.

Score ties are resolved by the original deterministic evaluation index:

```text
higher score first
then smaller original index
```

This rule prevents arbitrary ordering inside tied score groups.

## Evaluation Metrics

The primary metric is:

```text
Area Under the Risk-Coverage Curve (AURC)
```

Lower AURC indicates better selective ranking.

Complementary metrics include:

- normalized AURC;
- risk-coverage curves;
- matched-coverage selective accuracy;
- matched-coverage selective risk.

## Statistical Uncertainty

The final N=3,000 comparison uses paired bootstrap analysis with:

```text
resamples             = 5000
bootstrap seed        = 17
evaluation-order seed = 17
confidence interval   = 95% percentile
```

For each alternative:

```text
Delta AURC =
    method AURC
    - confidence-only AURC
```

Positive Delta AURC therefore favors confidence only.

Bootstrap analysis is performed after predictions and ranking rules are fixed.

It is used for uncertainty estimation rather than tuning.

## Rank Diagnostics

The final analysis also evaluates how verifier-based fusion changes the
ordering of correct and incorrect candidates.

Tie-aware correct-incorrect pair comparisons are used rather than assigning
arbitrary integer ranks within tied groups.

The rank diagnostic is descriptive and does not alter final evaluation scores.

## Error Analysis

The final verifier error analysis uses the same canonical correctness function
as the main ranking evaluation.

It is regenerated with:

```bash
python -m src.analysis.generate_final_error_analysis
```

The error analysis is diagnostic only.

Final verifier rules are not modified after examining these held-out errors.

## Hypothesis and Observed Outcome

The working hypothesis was that additional verification signals could improve
the risk-coverage trade-off over confidence alone.

The observed final results do not support that hypothesis in this experimental
setting.

Confidence only has the lowest AURC at:

```text
N = 500
N = 1000
N = 2000
N = 3000
```

At N=200, confidence + self-verifier is slightly better.

The N=3,000 confidence-only advantage is also supported by paired bootstrap
Delta AURC intervals that remain above zero for all four alternatives.

## Scope

The design supports conclusions only for the implemented experimental setting:

- SQuAD v2;
- one pretrained extractive QA backbone;
- one QA2D model;
- one shared MNLI verifier backbone;
- the implemented confidence and verifier scores;
- fixed primary fusion rules;
- the recorded held-out protocol.

It does not establish a universal result about verification, language-model
reliability, or high-stakes deployment.