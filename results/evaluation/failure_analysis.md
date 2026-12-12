
# Formal Evaluation — Failure and Overcorrection Analysis

**Group:** 160
**Date:** 2026-12-12
**Phase:** 18D
**Model:** vennify/t5-base-grammar-correction
**Configurations:** Basic T5 and Guarded T5

## 1. Evaluation Overview

The formal evaluation used a frozen dataset of 40 newly
authored sentences, including 28 grammatically incorrect
sentences and 12 grammatically correct controls.

Both configurations achieved 31/40 exact matches (77.50%).
Among the incorrect sentences, 19/28 (67.86%) were corrected
exactly according to the reference answers.

The guarded configuration improved edit-level precision
from 90.91% to 95.24% and F0.5 from 84.75% to 87.72%,
while recall remained unchanged at 66.67%.

## 2. Complete Failure Inventory

| ID | Category | Basic T5 | Guarded T5 |
|---|---|---|---|
| E001 | Subject-verb agreement | Missed | Missed |
| E007 | Verb tense/aspect | Non-exact correction | Non-exact correction |
| E009 | Articles/determiners | Meaning-changing correction | Rejected correction |
| E015 | Prepositions | Missed | Missed |
| E016 | Prepositions | Missed | Missed |
| E017 | Pronouns | Missed | Missed |
| E022 | Word order | Missed | Missed |
| E023 | Word order | Missed | Missed |
| E024 | Word order | Missed | Missed |

## 3. Detailed Failure Cases

### Case 1 — Missed Subject-Verb Agreement (E001)

Original:
The quality of these products vary considerably.

Reference:
The quality of these products varies considerably.

Basic T5:
The quality of these products vary considerably.

Guarded T5:
The quality of these products vary considerably.

Observation:
Both configurations failed to correct the verb.

Possible reason:
The intervening plural noun "products" may interfere with
identification of the singular subject "quality".

Suggested improvement:
Use dependency-based subject-verb agreement validation
or additional targeted training examples involving
intervening nouns.

### Case 2 — Aspect-Changing Correction (E007)

Original:
They are prepare for the conference.

Reference:
They are preparing for the conference.

Basic T5:
They prepare for the conference.

Guarded T5:
They prepare for the conference.

Guard decision:
passed_safeguards

Observation:
The generated sentence is grammatical but changes the
intended progressive aspect to the simple present.

Possible reason:
The model may prefer deleting the auxiliary verb rather
than correcting the form of the main verb. The guard
does not explicitly verify preservation of verbal aspect.

Suggested improvement:
Introduce context-sensitive checks for tense and aspect
preservation before accepting generated corrections.

### Case 3 — Lexical Meaning Loss (E009)

Original:
Ravi is an software engineer.

Reference:
Ravi is a software engineer.

Basic T5:
Ravi is an engineer.

Guarded T5:
Ravi is an software engineer.

Guard decision:
lexical_content_changed

Observation:
The basic model removed "software" rather than correcting
the indefinite article. This removed occupational detail
from the original sentence.

The guard rejected the candidate and preserved the
original sentence. However, the article error remained.

Possible reason:
The sequence-to-sequence model generated a grammatical
sentence without fully preserving its lexical content.

Suggested improvement:
Apply targeted article correction or generate alternative
candidates when the primary candidate fails the
meaning-preservation checks.

### Case 4 — Missed Word Order Error (E022)

Original:
I do not know where is the nearest station.

Reference:
I do not know where the nearest station is.

Basic T5:
I do not know where is the nearest station.

Guarded T5:
I do not know where is the nearest station.

Observation:
Neither configuration corrected the embedded question.

Possible reason:
The model may fail to distinguish direct-question word
order from the declarative word order required within
an embedded question.

Suggested improvement:
Introduce syntactic checks for embedded interrogative
clauses or use targeted fine-tuning examples.


### Case 5 — Unnecessary Correction of a Correct Sentence
(Historical Development Experiment)

Model:
TinyLlama (historical alternative model)

Test ID:
10

Original:
The students completed their assignments.

Reference:
The students completed their assignments.

Predicted:
Sentencia:
Los estudiantes completaron sus tareas.

Observation:
The model unnecessarily translated a grammatically
correct English sentence into Spanish and introduced
an additional output prefix.

The output violated the requirement to preserve correct
English sentences without unnecessary modification.

Possible reason:
The model may have insufficient task-specific instruction
following capabilities and may confuse grammar correction
with translation or general text generation.

Suggested improvement:
Use a task-specific grammar correction model, validate
the output language, enforce output format constraints,
and reject unnecessary lexical modifications.

Evidence:
[Historical TinyLlama baseline results](../nlp/llm_baseline_results.csv)

Evaluation distinction:
This failure was observed during the earlier model
selection experiment, not during the formal 40-sentence
T5 evaluation.

Both formal T5 configurations preserved all 12 correct
control sentences. Therefore, the historical failure is
reported separately and is not included in the formal
evaluation metrics.

## 4. Category-Level Observations

| Category | Exact matches | Accuracy |
|---|---:|---:|
| Subject-verb agreement | 3/4 | 75% |
| Verb tense/aspect | 3/4 | 75% |
| Articles/determiners | 3/4 | 75% |
| Prepositions | 2/4 | 50% |
| Pronouns | 3/4 | 75% |
| Word order | 1/4 | 25% |
| Noun number | 4/4 | 100% |
| Correct controls | 12/12 | 100% |

Both configurations achieved identical category-level
exact-match results.

Word order was the weakest category, while noun number
was the strongest grammatical error category.

The category-level results are descriptive because each
grammatical error category contains only four examples.

## 5. Overcorrection Analysis

Overcorrection is defined operationally as any textual
modification to a grammatically correct control sentence.

Overcorrection rate =
Modified correct controls / Total correct controls

| Metric | Basic T5 | Guarded T5 |
|---|---:|---:|
| Correct controls | 12 | 12 |
| Preserved controls | 12 | 12 |
| Modified controls | 0 | 0 |
| Overcorrection rate | 0.00% | 0.00% |
| Control preservation rate | 100% | 100% |

No unnecessary correction of a correct control sentence
was observed in the formal evaluation.

Consequently, this experiment does not demonstrate a
reduction in control-sentence overcorrection attributable
to the guard.

The absence of observed overcorrection does not establish
that the model will never overcorrect unseen inputs.

Potential methods to reduce overcorrection include:

- Preserving named entities, numbers and technical terms.
- Restricting unnecessary lexical substitutions.
- Validating grammatical edits before acceptance.
- Checking semantic consistency between input and output.
- Introducing calibrated correction confidence thresholds.
- Evaluating additional diverse correct control sentences.

## 6. Guard Effectiveness

The guard evaluated 40 model candidates:

- Accepted candidates: 39
- Rejected candidates: 1
- Rejection rate: 2.50%
- Reference-correct candidates rejected: 0
- Exact-match improvements: 0
- Exact-match degradations: 0
- Correct-control overcorrections prevented: 0

The guard rejected E009 because lexical content changed.

This reduced false-positive edits from two to one while
retaining all 20 true-positive edits.

Precision increased by 4.33 percentage points and F0.5
increased by 2.97 percentage points.

Recall and exact-match accuracy remained unchanged.

The guard improved edit-level performance and preserved
meaning in the observed lexical-deletion case, but it
did not recover the required grammatical correction.

## 7. Evaluation Limitations

- The dataset contains only 40 newly authored sentences.
- Each grammatical error category contains four examples.
- The dataset is separate from scanned development
  examples, but overlap with the model's original
  pretraining corpus cannot be established.
- Single-reference evaluation may penalize alternative
  valid grammatical corrections.
- ERRANT-style edit matching measures agreement with
  reference edits rather than full semantic equivalence.
- The guard does not comprehensively verify tense,
  aspect, semantic roles or negation scope.
- No correct-control overcorrection was observed, limiting
  the assessment of guard effectiveness for this failure
  type.

## 8. Conclusion

The guarded T5 configuration remains the selected
application configuration because it improved edit-level
precision and F0.5 without reducing recall or exact-match
accuracy in this evaluation.

The experiment demonstrates a practical benefit of
rejecting meaning-changing corrections.

Further improvements should prioritize missed grammatical
errors, word order, context-sensitive corrections and
semantic preservation.
