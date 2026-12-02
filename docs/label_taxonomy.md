# Label Taxonomy

## Purpose

This document defines the labels, correctness semantics, and ranking signals
used in the final selective-QA experiments.

The final analysis distinguishes between:

- dataset answerability;
- forced-answer QA correctness;
- native no-answer behavior;
- question-aware claim validity;
- question-aware NLI labels;
- answer-support/self-verification labels;
- ranking scores.

These concepts serve different purposes and should not be treated as
interchangeable labels.

## 1. Dataset Answerability

### `is_answerable = true`

The SQuAD v2 example contains at least one benchmark reference answer.

### `is_answerable = false`

The SQuAD v2 example is annotated as unanswerable.

Answerability comes from the dataset and is not manually re-annotated during
the final experiment.

## 2. Forced-Answer QA Correctness

The five primary selective-ranking methods operate over forced-answer QA
candidates.

Canonical correctness is implemented by:

```text
src.calibration.calibration_metrics.is_prediction_correct
```

### Answerable examples

For an answerable example, the forced-answer candidate is correct when its
normalized prediction exactly matches at least one normalized reference answer.

### Unanswerable examples

For an unanswerable example in the forced-answer ranking experiment, the
forced-answer candidate is treated as incorrect.

This rule is explicit.

A non-empty forced prediction that becomes empty only after text normalization,
such as punctuation-only text, must not be interpreted as a successful
abstention.

The final evaluation therefore does not infer correctness on forced-answer
unanswerable examples solely from:

```text
normalize(prediction) == ""
```

In the final N=3,000 held-out forced-answer evaluation:

```text
correct   = 1267
incorrect = 1733
accuracy  = 0.422333
```

The project does not use a `PARTIALLY_CORRECT` category in this final ranking
evaluation.

## 3. Native No-Answer Behavior

The repository also contains a separate native no-answer baseline.

In that experiment, the pretrained QA model is allowed to produce its own
no-answer output.

A successful native abstention on an unanswerable example can therefore count
as task-level correctness.

This is different from the five primary forced-answer ranking methods and must
not be used to redefine their candidate correctness.

The distinction is:

```text
forced-answer experiment:
    unanswerable forced candidate -> incorrect

native no-answer baseline:
    correct abstention may be task-correct
```

## 4. Question-Aware Claim Validity

The question-aware semantic verifier converts the question-answer pair into a
declarative claim.

### `qa_claim_valid = true`

The generated claim passes the structural validation rules required before NLI
scoring.

### `qa_claim_valid = false`

The generated claim fails one or more structural validation rules.

Observed validation reasons include:

- `ANSWER_NOT_PRESERVED`
- `NUMBER_NOT_PRESERVED`
- `QUESTION_FORM`
- `NEGATION_NOT_PRESERVED`
- `ANSWER_ONLY_FRAGMENT`
- `TOO_SHORT`

A single invalid claim can have multiple validation reasons.

Invalid claims are assigned semantic ranking score:

```text
0.0
```

and are not passed to the NLI model.

Claim validity describes the generated verification claim, not the correctness
of the original QA candidate.

## 5. Question-Aware NLI Labels

For valid claims, the question-aware verifier evaluates the declarative claim
against the supplied context.

### `ENTAILMENT`

The NLI model assigns the strongest support to entailment.

### `CONTRADICTION`

The NLI model assigns the strongest support to contradiction.

### `NEUTRAL`

The NLI model assigns the strongest support to the neutral relation.

### `INVALID_CLAIM`

The generated claim failed structural validation before NLI evaluation.

These are verification labels rather than QA correctness labels.

In the final N=3,000 held-out prediction set:

| Label | Count | Correct | Incorrect |
|---|---:|---:|---:|
| `ENTAILMENT` | 1,622 | 936 | 686 |
| `CONTRADICTION` | 713 | 54 | 659 |
| `NEUTRAL` | 332 | 133 | 199 |
| `INVALID_CLAIM` | 333 | 144 | 189 |

An `ENTAILMENT` label therefore does not guarantee benchmark correctness.

Similarly, `CONTRADICTION`, `NEUTRAL`, and `INVALID_CLAIM` do not directly
determine QA correctness.

## 6. Claim-Validity Counts

The final prediction set contains:

| Claim validity | Count | Correct | Incorrect |
|---|---:|---:|---:|
| Valid | 2,667 | 1,123 | 1,544 |
| Invalid | 333 | 144 | 189 |

Invalid claim generation is therefore not equivalent to incorrect QA
prediction.

## 7. Answer-Support / Self-Verification Labels

The second verification path produces:

### `SUPPORTED`

The verifier score is above the configured support threshold.

### `UNCERTAIN`

The verifier score lies between the rejection and support thresholds.

### `REJECTED`

The verifier score is below the configured rejection threshold.

In the final N=3,000 held-out prediction set:

| Label | Count | Correct | Incorrect |
|---|---:|---:|---:|
| `SUPPORTED` | 886 | 542 | 344 |
| `UNCERTAIN` | 1,791 | 711 | 1,080 |
| `REJECTED` | 323 | 14 | 309 |

These labels are diagnostically related to correctness but do not define it.

For example, an incorrect candidate can still be labeled `SUPPORTED`, and a
correct candidate can be labeled `REJECTED`.

## 8. Self-Verification Score

The raw answer-support/self-verification score lies in:

```text
[-1, 1]
```

For the final ranking comparison, it is mapped into `[0, 1]`:

```text
normalized_self =
    (raw_self + 1) / 2
```

This normalized score is used for ranking and fusion.

## 9. Confidence Signal

Confidence is derived from the QA model's answer-vs-null margin.

Temperature scaling transforms this margin into a calibrated probability.

Because temperature scaling with a positive temperature is monotonic, it does
not change the confidence-only ordering.

The calibrated value is nevertheless used as the probability-scale confidence
input in the final experiment.

## 10. Final Ranking Signals

The five primary ranking methods are:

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

These primary fusion rules are not tuned using held-out test labels.

A separate calibration-only weight search is reported as an auxiliary
experiment.

## 11. Ranking Versus Correctness

The ranking score does not alter the underlying QA candidate.

Instead, it changes where that candidate appears in the selective ordering.

Therefore:

```text
QA correctness
    != verifier label

QA correctness
    != ranking score

claim validity
    != QA correctness

semantic entailment
    != exact-match correctness
```

All five primary methods rank the same final forced-answer candidates.

They therefore share the same full-coverage candidate accuracy.

## 12. Interpretation Rules

The final analysis keeps the following concepts separate:

- **answerability** describes the benchmark example;
- **forced-answer correctness** describes the QA candidate;
- **native abstention correctness** belongs to the separate native baseline;
- **claim validity** describes whether the QA2D claim is structurally usable;
- **NLI labels** describe the NLI relation between context and claim;
- **self-verification labels** describe answer-support judgments;
- **ranking scores** determine selective ordering.

Keeping these semantics separate prevents post-routing behavior, normalization
artifacts, or verifier labels from silently changing the definition of the
underlying forced-answer QA candidate.

## 13. Scope

This taxonomy documents the labels and semantics used by the final experiments
in this repository.

It is not proposed as a general annotation standard for open-domain QA,
generative language models, conversational systems, or high-stakes
applications.