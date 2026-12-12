
# Formal Evaluation — Experimental Results

**Group:** 160
**Task:** Task 4 — Experimental Evaluation and Error Analysis
**Date:** 2026-12-12

## 1. Objective

Evaluate the grammatical error correction application
using previously unused development examples and compare
basic T5 correction against T5 correction with an
overcorrection prevention mechanism.

## 2. Evaluation Dataset

| Attribute | Value |
|---|---:|
| Total sentences | 40 |
| Grammatically incorrect sentences | 28 |
| Grammatically correct controls | 12 |
| Target grammatical error categories | 7 |
| Unique sentence IDs | 40 |
| Unique input sentences | 40 |
| Development files checked for overlap | 52 |
| Exact input overlaps detected | 0 |

The evaluation dataset was authored separately from the
earlier development experiments and frozen before
model inference.

Dataset SHA256:

`22563d46ce2cd82ff99e67a7d9f557953154c5627ae917b122b2a23ff33a46ec`

The overlap check does not establish absence from the
pretrained model's original training corpus.

## 3. Experimental Configuration

| Parameter | Value |
|---|---|
| Model | vennify/t5-base-grammar-correction |
| Execution device | Apple MPS |
| Configuration A | Basic T5 |
| Configuration B | Guarded T5 |
| Beam size | 4 |
| Sampling | Disabled |
| Maximum input tokens | 512 |
| Maximum new tokens | 512 |
| Guard edit ratio threshold | 0.45 |
| Spelling correction | Disabled |
| Actual model generations | 40 |
| Configuration-level evaluations | 80 |
| Training or fine-tuning | None |

Both configurations used identical model-generated
candidates to isolate the effect of the correction guard.

## 4. Evaluation Methodology

ERRANT was used to extract reference and predicted edits.

An edit was considered correct when its original token
span and replacement text matched a reference edit.

True positives (TP), false positives (FP) and false
negatives (FN) were aggregated across the evaluation
dataset before calculating the metrics.

### Metric Definitions

- Precision = TP / (TP + FP)
- Recall = TP / (TP + FN)
- F0.5 = (1.25 × Precision × Recall) /
  (0.25 × Precision + Recall)
- Exact-match accuracy = Exact reference matches /
  Total sentences
- Correction success rate = Exactly corrected erroneous
  sentences / Total erroneous sentences
- Overcorrection rate = Modified correct controls /
  Total correct controls

Precision measures the reliability of predicted edits,
while recall measures coverage of required corrections.

F0.5 emphasizes precision because unnecessary or
incorrect edits may damage the original meaning.

Exact-match accuracy provides an interpretable
sentence-level evaluation measure.

Overcorrection rate evaluates the ability to preserve
grammatically correct sentences.

## 5. Comparative Results

| Metric | Basic T5 | Guarded T5 |
|---|---:|---:|
| Total sentences | 40 | 40 |
| Reference edits | 30 | 30 |
| Predicted edits | 22 | 21 |
| True positives | 20 | 20 |
| False positives | 2 | 1 |
| False negatives | 10 | 10 |
| Precision | 90.91% | 95.24% |
| Recall | 66.67% | 66.67% |
| F0.5 | 84.75% | 87.72% |
| Exact-match accuracy | 77.50% | 77.50% |
| Exact matches | 31/40 | 31/40 |
| Correction success rate | 67.86% | 67.86% |
| Incorrect sentences fully corrected | 19/28 | 19/28 |
| Missed corrections | 7 | 8 |
| Non-exact corrections | 2 | 1 |
| Overcorrection rate | 0.00% | 0.00% |
| Correct controls preserved | 12/12 | 12/12 |
| Valid pipeline responses | 40/40 | 40/40 |

## 6. Category-Level Performance

| Category | Basic T5 | Guarded T5 |
|---|---:|---:|
| Subject-verb agreement | 75% | 75% |
| Verb tense/aspect | 75% | 75% |
| Articles/determiners | 75% | 75% |
| Prepositions | 50% | 50% |
| Pronouns | 75% | 75% |
| Word order | 25% | 25% |
| Noun number | 100% | 100% |
| Correct controls | 100% | 100% |

These percentages represent sentence-level exact-match
accuracy within each intended error category.

Word order was the weakest category, while noun number
was the strongest grammatical error category.

## 7. Effect of the Correction Guard

| Metric | Result |
|---|---:|
| Candidates evaluated | 40 |
| Candidates accepted | 39 |
| Candidates rejected | 1 |
| Rejection rate | 2.50% |
| Reference-correct candidates rejected | 0 |
| Precision improvement | 4.33 percentage points |
| F0.5 improvement | 2.97 percentage points |
| Recall change | 0 percentage points |
| Exact-match accuracy change | 0 percentage points |
| Correct-control overcorrections prevented | 0 |

The guard rejected a candidate that removed the word
"software" from the sentence "Ravi is an software
engineer."

The original occupational information was preserved,
although the grammatical error remained.

The rejection reduced false-positive edits by 50%
without losing any correctly predicted reference edits.

This demonstrates a meaning-preservation benefit rather
than an improvement in sentence-level exact-match
accuracy.

## 8. Failure Analysis

The evaluation identified nine non-exact sentences
in both configurations.

Representative failure cases include:

- E001: Missed subject-verb agreement.
- E007: Change from progressive aspect to simple present.
- E009: Removal of occupational information by basic T5.
- E022: Missed embedded-question word order correction.

No unnecessary correction of a correct control sentence
was observed in the formal T5 evaluation.

A historical TinyLlama experiment demonstrated an
unnecessary translation of a grammatically correct
English control sentence. This historical observation
is reported separately from the formal T5 metrics.

Detailed analysis:

[Failure and overcorrection analysis](failure_analysis.md)

## 9. Limitations and Future Improvements

The evaluation dataset is relatively small and contains
only four examples per grammatical error category.

Single-reference edit matching may penalize alternative
valid corrections.

The correction guard cannot comprehensively verify
semantic equivalence, tense, aspect or negation scope.

The absence of observed overcorrection does not establish
that overcorrection cannot occur on future inputs.

Future improvements should prioritize:

- Context-sensitive subject-verb agreement detection.
- Embedded-question and word order correction.
- Tense and aspect preservation.
- Alternative candidate generation after guard rejection.
- Larger and more diverse held-out evaluation datasets.

## 10. Reproducibility

From the repository root, activate the existing Python
environment and execute:

    source .venv311/bin/activate
    python -m scripts.run_formal_evaluation

The evaluation runner verifies the frozen dataset
fingerprint and prevents existing formal result files
from being silently overwritten.

Archive existing generated results before rerunning.

## 11. Supporting Evidence

- [Frozen evaluation dataset](../../evaluation/test_sentences.json)
- [Evaluation runner](../../scripts/run_formal_evaluation.py)
- [Dataset validation](dataset_validation.txt)
- [Sentence-level results](formal_evaluation_results.csv)
- [Detailed responses](formal_evaluation_responses.json)
- [Machine-readable summary](formal_evaluation_summary.json)
- [Configuration comparison](configuration_comparison.csv)
- [Execution report](formal_evaluation_report.txt)
- [Failure analysis](failure_analysis.md)

## 12. Conclusion

The guarded T5 configuration achieved 95.24% precision,
66.67% recall, 87.72% F0.5 and 77.50% exact-match accuracy.

Compared with basic T5, the guarded configuration
improved precision and F0.5 without reducing recall
or exact-match accuracy.

Both configurations preserved all 12 grammatically
correct control sentences.

The guarded T5 configuration remains the selected
application configuration based on its observed
meaning-preservation benefit and edit-level performance.
