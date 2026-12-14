# NLP Applications — Assignment 1: Grammar Error Correction

**Course:** AIMLCZG519 — NLP Applications  
**Group:** 160  
**Status:** Dataset, NLP engine, Flask backend, frontend and formal evaluation complete and tested. Local and BITS VM end-to-end demonstrations complete; all five analytical answers documented. Cropped VM screenshot replacements uploaded; consolidated technical report and submission remain.

## 1. Objective

Build a grammar error correction (GEC) application that identifies, classifies and corrects grammatical errors while preserving the original meaning and avoiding unnecessary edits. The planned application exposes a Flask API and a browser-based interface, supported by quantitative evaluation and a technical report.

Target error categories include subject–verb agreement, verb tense/aspect, articles/determiners, prepositions, pronoun agreement, word order and noun number.

## 2. Team responsibilities

The workstream allocation was revised based on team availability.

| Member | Current responsibility |
|---|---|
| Utsav Lakshkar | Dataset, NLP engine, Flask backend, frontend, formal evaluation, analytical answers and application verification |
| Sandya | Technical report preparation and documentation |
| Akesh | Originally assigned Flask backend |
| Aparna | Originally assigned formal evaluation |

The remaining implementation is being developed directly on the main branch.
Actual contributions are reflected in the repository history and final report.

## 3. Repository structure

Current application repository layout:

```text
.
├── README.md
├── requirements.txt
├── app.py                       # Flask application
├── templates/index.html         # Web interface
├── static/style.css             # Responsive styling
├── static/script.js             # API integration and rendering
├── docs/analytical_answers_q1_q2_q5.md
├── docs/analytical_answers_q3_q4.md
├── notebooks/
│   ├── 01_dataset_analysis.ipynb
│   └── 02_nlp_engine.ipynb
├── evaluation/test_sentences.json # Frozen formal evaluation dataset
├── scripts/                     # Dataset, experiments, testing and consolidation
├── src/nlp/
│   ├── __init__.py
│   ├── preprocessing.py
│   ├── correction_engine.py
│   ├── llm_corrector.py
│   ├── error_classifier.py
│   ├── spell_checker.py
│   ├── correction_guard.py
│   └── grammar_pipeline.py
├── results/nlp/                 # Recorded CSV, JSON, XML and text reports
├── results/backend/             # API verification evidence
├── results/evaluation/          # Formal evaluation evidence
├── results/frontend/            # Frontend verification evidence
├── results/linting/             # NLP code quality evidence
├── tests/test_app.py             # Flask API and frontend delivery tests
├── tests/test_nlp_engine.py
└── wi+locness/                   # Dataset documentation and licences
```

Raw and processed dataset files, virtual environments and webinar reference materials are excluded from version control. Notebook outputs are retained for review.

## 4. Environment setup

Development environment: Apple M4 MacBook Air, 16 GB RAM, macOS 26.7.3 (ARM64), Python 3.11.18. T5 inference was executed using PyTorch MPS.

Core dependencies: Flask 3.1.3, PyTorch 2.15.0, Transformers 4.57.6, ERRANT 3.0.2, spaCy, English spaCy model, pandas, matplotlib, requests and Jupyter tooling.

From the repository root, using [uv](https://docs.astral.sh/uv/):

```bash
uv python install 3.11
uv venv --python 3.11 .venv311
source .venv311/bin/activate
uv pip install --python .venv311/bin/python -r requirements.txt
python -m spacy download en_core_web_sm
```

The requirements file is a snapshot of the Mac development environment; platform-specific packages may require adjustment on Linux or Windows. Cross-platform installation has not yet been validated.

Ollama is optional and required only for Qwen experiments. It is not required for dataset processing, ERRANT classification or T5 inference.

## 5. Dataset preparation (Task 1)

### Source

The project uses the BEA-2019 W&I+LOCNESS development data in document-level JSON format from [doc-gec](https://github.com/chrisjbryant/doc-gec). See the retained [dataset documentation](wi+locness/readme.txt) and [W&I](wi+locness/licence.wi.txt) / [LOCNESS](wi+locness/license.locness.txt) licences.

The A, B, C and N subsets cover learner proficiency levels and native English writing. Obtain the source files in accordance with their respective licences. The repository does not distribute the raw corpus or derived CSV files directly; redistribution permissions for retained notebook examples should be reviewed before final submission.

### Reproduction

Place the original A.dev.json, B.dev.json, C.dev.json and N.dev.json files in data/raw/json/.

```bash
mkdir -p data/raw/json data/processed
cat data/raw/json/[ABCN].dev.json > data/raw/json/ABCN.dev.json
python scripts/json_to_m2.py data/raw/json/ABCN.dev.json \
    -out data/processed/ABCN.dev.gold.sent.m2 -gold
python scripts/prepare_dataset.py
```

The conversion script uses the installed English spaCy model. ERRANT 3.0.2 may produce category differences from the older upstream annotation tooling.

### Processing methodology

- Normalize whitespace without lowercasing or removing punctuation, preserving grammatical information.
- Parse M2 sentence and annotation records; preserve annotator identity and token boundaries.
- Validate token spans and non-overlapping edits; apply edits from right to left.
- Retain no-op annotations as correct-sentence controls.
- Generate sentence-level and edit-level CSVs and a JSON summary.

Generated files (local, ignored by Git):

| File | Purpose |
|---|---|
| data/processed/ABCN.dev.gold.sent.m2 | Sentence-level annotated corpus |
| data/processed/gec_sentences.csv | Original/corrected pairs, annotator IDs, error labels and counts |
| data/processed/gec_edits.csv | Individual annotated edits and token offsets |
| data/processed/dataset_summary.json | Dataset counts, coverage and validation |

### Recorded dataset statistics

| Metric | Count |
|---|---:|
| Source sentences / sentence–annotator pairs | 4,473 |
| Total annotations | 9,208 |
| Non-noop edits | 7,625 |
| No-op annotations | 1,583 |
| Pairs with annotated errors | 2,890 |
| Pairs without annotated errors | 1,583 |

| Target category | Annotations |
|---|---:|
| Articles/determiners | 805 |
| Prepositions | 739 |
| Verb tense | 480 |
| Noun number | 228 |
| Pronouns | 204 |
| Subject–verb agreement | 143 |
| Word order | 95 |
| **Total mapped target annotations** | **2,694** |

All seven broad target groups are represented, exceeding the minimum four-category requirement. General pronoun and tense labels do not establish that every edit concerns agreement or aspect specifically. Unknown annotations (171) warrant review.

Six dataset integrity checks passed: format, token spans, overlapping edits, annotator separation, category coverage and annotation consistency.

### Dataset analysis notebook

[01_dataset_analysis.ipynb](notebooks/01_dataset_analysis.ipynb) documents acquisition, preprocessing, distribution, sentence complexity, examples and validation. Two empty corrected targets are excluded from the notebook's paired-text analysis, leaving 4,471 pairs; the underlying dataset remains unchanged.

To execute after preparing the data:

```bash
python -m ipykernel install --user --name nlp-gec --display-name "Python 3.11 (NLP GEC)"
jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.kernel_name=nlp-gec notebooks/01_dataset_analysis.ipynb
```

No model fine-tuning has been performed.

## 6. NLP correction engine (Task 2)

| Component | Responsibility |
|---|---|
| [preprocessing](src/nlp/preprocessing.py) | Whitespace normalization and spaCy sentence segmentation |
| [correction engine](src/nlp/correction_engine.py) | Pretrained T5 sequence-to-sequence inference |
| [alternative backend](src/nlp/llm_corrector.py) | Optional Qwen correction |
| [classifier](src/nlp/error_classifier.py) | ERRANT edit alignment, categories and character offsets |
| [spelling](src/nlp/spell_checker.py) | Optional dictionary-based suggestions; no automatic replacement |
| [guard](src/nlp/correction_guard.py) | Conservative candidate validation |
| [pipeline](src/nlp/grammar_pipeline.py) | Orchestration, explanations and structured responses |

Input → normalization → sentence segmentation → T5 candidate → guard → ERRANT classification → explanations and JSON. Optional spelling suggestions are computed separately from the original sentence.

T5 uses `vennify/t5-base-grammar-correction`, four beams, sampling disabled, a 512-token input limit including the task prefix and up to 512 generated tokens. Device priority is CUDA, MPS, CPU. Model weights are downloaded on first use if not cached. No additional training or fine-tuning was performed.

The guard protects numeric content, identifiers, proper nouns, acronyms, technical tokens and negation terms; checks lexical content and edit extent; and allows recognized grammatical inflections and word-order changes. Its default maximum edit ratio is 0.45, with defined exceptions. It does not guarantee semantic equivalence.

The optional Qwen backend uses qwen2.5:3b, temperature 0, seed 42 and a 512-token generation budget. It is not a mandatory second inference step. The default public pipeline uses guarded T5 with dictionary spelling suggestions disabled.

### Webinar adaptation

The November 2026 webinars informed preprocessing, paired-text preparation, edit-distance spelling suggestions and the alternative LLM request structure. Adaptations preserve case and punctuation, protect sensitive lexical content, add error handling and expose a common correction interface. Webinar notebooks are not distributed.

## 7. Baseline experiments and model selection

All three models were evaluated on the same ten illustrative development sentences (nine erroneous sentences and one correct control).

| Metric | T5 | Qwen2.5-3B | TinyLlama (retired) |
|---|---:|---:|---:|
| Exact matches | 8/10 | 8/10 | 0/10 |
| Exact-match accuracy | 80% | 80% | 0% |
| Erroneous sentences corrected exactly | 7/9 | 7/9 | 0/9 |
| Correct control changed | 0/1 | 0/1 | 1/1 |
| Mean latency (s) | 0.2314 | 0.3863 | 0.5860 |
| Mean excluding first inference (s) | 0.2005 | 0.2448 | 0.5660 |
| First inference (s) | 0.5089 | 1.6597 | 0.7659 |

**Selected deployment configuration:** T5 is the primary model because it matches Qwen's exact-match performance with lower mean latency and cleaner output on these cases. Qwen is retained for optional comparison. TinyLlama is retired from execution because of unwanted translation, prefixes, repetitive text and introduced errors.

Both T5 and Qwen failed to correct “He bought an university book.” to “He bought a university book.” and “I have seen him yesterday.” to “I saw him yesterday.” Qwen additionally repeated the article-error sentence. Four TinyLlama predictions contained correct corrections with unwanted prefixes; the recorded raw exact-match score remains zero.

These are smoke tests, not formal unseen evaluation. The single correct control is insufficient to establish a reliable overcorrection rate. The missed-correction metric counts unchanged predictions and can undercount semantic misses when irrelevant text is added. Model loading and first-inference timings differ across PyTorch and Ollama and are not directly comparable.

### Reproduce experiments only when needed

T5 (running this command overwrites the existing T5 baseline files; preserve them first):

```bash
python scripts/run_t5_baseline.py
```

Optional Qwen: install Ollama if needed, start the server in a separate terminal, and obtain the approved model only if it is not already installed.

```bash
ollama serve
```

In another terminal:

```bash
ollama list
# Only if Qwen is missing:
ollama pull qwen2.5:3b
python scripts/run_llm_baseline.py --model qwen2.5:3b --output-prefix qwen2_5_3b_recheck
```

### Model execution policy

Only qwen2.5:3b is allowed through the Ollama CLI runner and correction interfaces. The allowlist is validated before inference in the constructor and standalone function. TinyLlama is not an executable configuration; its CSV and JSON are historical evidence only. The llm_baseline output prefix is reserved to protect those results in the LLM runner. Do not download or execute the retired model.

The restrictions apply to current repository interfaces, not arbitrary external terminal commands or future code changes.

## 8. Component and integrated development evaluation

| Experiment | Result | Rate |
|---|---:|---:|
| ERRANT gold-pair category agreement | 7/8 | 87.50% |
| Spelling safeguards (synthetic dictionary) | 16/16 | 100% |
| Guard V1 controlled decisions | 22/24 | 91.67% |
| Guard V2 controlled decisions | 24/24 | 100% |
| Pipeline smoke tests (controlled candidates) | 16/16 | 100% |
| Basic T5 actual inference | 18/24 | 75% |
| Guarded T5 actual inference | 18/24 | 75% |
| Context-dependent correction | 3/4 | 75% |
| Controlled unsafe candidate rejection | 13/13 | 100% |
| Ordinary automated regression tests | 161/161 | 100% |

These metrics measure different capabilities and must not be pooled into a single accuracy score. ERRANT character offsets now pass validation. The remaining category disagreement is possessive determiner versus pronoun (she → his). The guard V2 accepts 11/11 valid controlled candidates and rejects 13/13 unsafe ones, compared with 9/11 and 13/13 for V1.

### Actual model inference comparison

| Metric | Basic T5 | Guarded T5 |
|---|---:|---:|
| Exact matches | 18/24 | 18/24 |
| Erroneous sentences corrected exactly | 11/17 | 11/17 |
| Missed corrections | 5 | 5 |
| Non-exact corrections | 1 | 1 |
| Correct controls preserved | 7/7 | 7/7 |
| Overcorrection rate | 0% | 0% |
| Estimated mean total latency | 203.386 ms | 204.033 ms |

Both configurations replayed identical actual T5 candidates. The guard accepted all 24 candidates; no improvement in actual-inference accuracy or overcorrection was observed. Controlled tests demonstrate specific rejection safeguards separately. Guard processing overhead was 0.647 ms (approximately 0.3181% estimated total latency increase).

Context-dependent examples include “The list of items are ready.” → “The list of items is ready.” and “The items on the list is ready.” → “The items on the list are ready.” The model missed article, tense, agreement, pronoun and word-order errors. It also accepted “She is reading books.” instead of the reference “She is reading a book.” for “She is reading book.”, illustrating ambiguous quantity.

### Automated regression testing

Recorded results: 161 passed, 2 expected failures, zero unexpected failures, errors or unexpected passes. Overall statement coverage is 302/369 (81.84%); targeted application coverage is 292/298 (97.99%), excluding the two model-inference wrappers. The suite uses controlled model outputs, actual ERRANT and guard logic, and a synthetic spelling dictionary. It does not exercise actual model generation.

```bash
python scripts/run_nlp_tests.py
```

This regenerates the regression reports; preserve existing evidence before rerunning. Expected failures document ambiguous noun-number changes and negation-scope changes.

## 9. Persisted evidence and notebooks

| Experiment | Details | Summary |
|---|---|---|
| T5 | [CSV](results/nlp/t5_baseline_results.csv) | [JSON](results/nlp/t5_baseline_summary.json) |
| Qwen | [CSV](results/nlp/qwen2_5_3b_baseline_results.csv) | [JSON](results/nlp/qwen2_5_3b_baseline_summary.json) |
| TinyLlama (historical) | [CSV](results/nlp/llm_baseline_results.csv) | [JSON](results/nlp/llm_baseline_summary.json) |
| ERRANT | [CSV](results/nlp/error_classification_results.csv) | [JSON](results/nlp/error_classification_summary.json) |
| Spelling | [CSV](results/nlp/spelling_evaluation_results.csv) | [JSON](results/nlp/spelling_evaluation_summary.json) |
| Guard V1 | [CSV](results/nlp/guard_v1_evaluation_results.csv) | [JSON](results/nlp/guard_v1_evaluation_summary.json) |
| Guard V2 | [CSV](results/nlp/guard_evaluation_results.csv) | [JSON](results/nlp/guard_evaluation_summary.json) |
| Pipeline | [CSV](results/nlp/pipeline_smoke_test_results.csv) | [JSON](results/nlp/pipeline_smoke_test_summary.json) |
| Integrated T5 | [CSV](results/nlp/integrated_evaluation_results.csv) | [JSON](results/nlp/integrated_evaluation_summary.json) |
| Regression | [Terminal](results/nlp/nlp_test_results.txt) | [JSON](results/nlp/nlp_test_summary.json) |
| Consolidated | [Models](results/nlp/consolidated_model_comparison.csv), [experiments](results/nlp/consolidated_experiment_results.csv) | [JSON](results/nlp/consolidated_nlp_summary.json) |

Additional evidence: [integrated report](results/nlp/integrated_evaluation_report.txt), [consolidated report](results/nlp/consolidated_nlp_report.txt), [coverage](results/nlp/nlp_test_coverage.json), [JUnit XML](results/nlp/nlp_test_results.xml).

Regenerate consolidated results from persisted summaries without model inference:

```bash
set -o pipefail
python scripts/consolidate_nlp_results.py 2>&1 | tee results/nlp/consolidated_nlp_report.txt
```

[01_dataset_analysis.ipynb](notebooks/01_dataset_analysis.ipynb) covers dataset preparation and analysis. [02_nlp_engine.ipynb](notebooks/02_nlp_engine.ipynb) contains 19 cells (9 executed code cells, no execution errors), model comparison, component results, charts, failure analysis, controlled pipeline demonstration and regression coverage. It reads persisted results without rerunning model inference.

### Code Quality and Linting

All 21 Python files within the NLP implementation, utility scripts and regression test suite were reviewed using Black, isort, Flake8 and Pylint.

| Quality Metric | Before | After |
|---|---:|---:|
| Black-compliant files | 0/21 | 21/21 |
| isort compliance | Non-compliant | Compliant |
| Flake8 violations | 109 | 0 |
| Pylint score | 8.10/10 | 9.41/10 |
| Missing docstrings before docstring cleanup | 106 | 0 |

The pylint score improved by 1.31 points (16.17%). Remaining design-related diagnostics were retained where further refactoring would introduce unnecessary implementation risk.

Post-cleanup regression testing confirmed 161 passed tests and two documented expected failures, with no unexpected failures. Python syntax compilation and Git whitespace validation also passed.

Supporting evidence:

- [Code quality and linting summary](results/linting/linting_summary.md)
- [Final pylint report](results/linting/pylint_after.txt)
- [Post-cleanup regression report](results/linting/regression_after.txt)
- [Complete linting evidence](results/linting/)

```bash
jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.kernel_name=nlp-gec notebooks/02_nlp_engine.ipynb
```

Preserve original experimental artifacts before rerunning experiment scripts.

## 10. Application integration and execution guide

### Backend — Flask application (Task 2A)

The Flask backend is implemented in [app.py](app.py) using Flask 3.1.3.
It exposes the existing NLP pipeline through a REST API without duplicating
the NLP processing logic.

#### Run the application

From the repository root:

```bash
source .venv311/bin/activate
python app.py
```

The application runs at `http://127.0.0.1:5000`.

| Endpoint | Method | Purpose |
|---|---|---|
| `/` | GET | Render the grammar correction web interface |
| `/correct` | POST | Accept input text and return grammatical corrections as JSON |

Example request:

```bash
curl -s -X POST http://127.0.0.1:5000/correct \
  -H "Content-Type: application/json" \
  -d '{"text":"She go to college every day."}'
```

The backend validates incoming requests before invoking the public NLP interface:

```python
from src.nlp import correct_text

response = correct_text("She go to college every day.")
```

The default pipeline uses guarded T5, cached model initialization and
synchronized access. First use may require model download and initialization.

| HTTP status | Meaning |
|---|---|
| 200 | Successful grammar correction response |
| 400 | Invalid JSON, invalid text or NLP input validation failure |
| 405 | Unsupported HTTP method |
| 415 | Unsupported request content type |
| 500 | Unexpected processing failure |

Unexpected processing failures are logged on the server and returned as safe
JSON error responses without exposing internal tracebacks.

#### Backend verification

| Verification | Result |
|---|---|
| Automated Flask API tests | 14/14 passed |
| Combined NLP and API regression tests | 175 passed, 2 expected failures |
| Unexpected regression failures | 0 |
| Actual T5 inference through Flask | Successful |
| Multi-sentence processing | Successful |
| Correct sentence preservation | Successful |
| Empty input handling | HTTP 400 verified |

API unit tests mock the NLP engine to isolate HTTP request handling.
Actual model inference was verified separately through the running Flask server.

The multi-sentence smoke test corrected "She go to college every day."
to "She goes to college every day." while preserving "He is a student."

The response contained two sentences, one correction, one unchanged sentence,
one classified error and zero rejected corrections.

#### Backend code quality

| Tool | Result |
|---|---|
| Black | Both Python files compliant |
| isort | No import-order violations |
| Flake8 | Zero violations |
| Pylint | 8.75/10 improved to 9.72/10 |

Seven pytest fixture-related warnings were resolved without warning
suppressions. The two remaining Pylint warnings concern early validation
returns and broad exception handling at the API boundary.

#### Backend evidence

- [API test results](results/backend/api_test_results.txt)
- [Combined regression results](results/backend/combined_regression_results.txt)
- [Actual API smoke-test response](results/backend/api_smoke_test.json)
- [Invalid input response](results/backend/api_invalid_input.txt)

Reproduce the automated tests:

```bash
python -m pytest tests/test_app.py tests/test_nlp_engine.py -q
```

The API smoke test is development verification, not a substitute for the
formal unseen evaluation required by Task 4.

### Frontend — HTML/CSS/JavaScript implementation (Task 3)

The responsive frontend uses native HTML, CSS and JavaScript without additional frontend dependencies.

| File | Purpose |
|---|---|
| [templates/index.html](templates/index.html) | Input form and result containers |
| [static/style.css](static/style.css) | Responsive styling and correction highlights |
| [static/script.js](static/script.js) | API integration, validation and dynamic rendering |

#### Functionality

- English sentence and paragraph input, Check Grammar and Clear buttons.
- Asynchronous JSON POST requests to `/correct` and dynamic results without page reloads.
- Summary statistics, sentence-level original and corrected text, error categories and explanations.
- Red highlighting of incorrect text, green highlighting of accepted replacements, and insertion/deletion handling.
- Loading indicators, duplicate-submission prevention, empty input validation, invalid response and network error handling.
- Responsive desktop and mobile layouts and safe text rendering using DOM APIs.

#### Running the application

Activate `.venv311`, execute `python app.py`, and open http://127.0.0.1:5000/ in a browser.

Example input: She go to college every day. He is a student.

Expected output: She goes to college every day. He is a student.

#### Frontend verification

| Verification | Result |
|---|---|
| HTML, CSS and JavaScript delivery | 3/3 HTTP 200 |
| Flask and frontend automated tests | 17 passed |
| Combined NLP and application regression | 178 passed, 2 expected failures |
| Manual browser verification | 10/10 passed |
| Mobile responsiveness | Verified at 390 x 748 pixels |
| Black, isort and Flake8 (tests/test_app.py) | Passed |
| Pylint (tests/test_app.py) | 10.00/10 |

Automated frontend tests verify resource delivery; JavaScript execution and user interaction were verified manually. Network failure handling and recovery were verified using Chrome Developer Tools offline simulation.

#### Verification evidence

- [Static resource delivery](results/frontend/static_delivery_results.txt)
- [Frontend automated tests](results/frontend/frontend_test_results.txt)
- [Combined regression results](results/frontend/combined_regression_results.txt)
- [Manual browser verification](results/frontend/browser_verification.md)

#### Limitations

- Correction quality depends on the underlying NLP model.
- An unchanged sentence does not guarantee grammatical correctness.
- When classified edits cannot reconstruct the exact corrected text, highlighting may cover a broader changed region.
- Actual server shutdown recovery was not independently verified under controlled conditions.

#### API response contract

The top-level response includes original_text, normalized_text, corrected_text, model, configuration, offset_reference, summary and results. Each sentence result contains:

| Field | Meaning |
|---|---|
| original, corrected | Normalized original and final accepted sentence |
| sentence_id | One-based sentence index |
| has_error | Whether accepted classified edits exist |
| error_category, error_categories, error_count | Human-readable classification |
| errors | Individual edits and explanations |
| changed, status | Final correction outcome |
| guard | enabled, accepted, reason, edit_ratio, proposed_correction |
| spelling_suggestions | Optional suggestions (disabled by default) |

Each edit includes incorrect, replacement, start, end, category, errant_category, edit_type and explanation. Offsets are zero-based, end-exclusive and relative to the individual normalized original sentence, not the raw paragraph. Insertions have zero-width offsets. Use sentence-local offsets for highlighting.

Status values: corrected, no_correction_suggested, correction_rejected, unclassified_change. A false has_error flag does not prove grammatical correctness. Rejected candidates must not be displayed as accepted corrections.

### Formal evaluation — Completed (Task 4)

The frozen evaluation dataset contains 40 newly authored sentences: 28 erroneous sentences across seven grammatical categories (four each) and 12 correct controls. The development overlap check scanned 52 files and found no exact input overlaps; absence from the pretrained model's training corpus cannot be established.

Both configurations share the same 40 actual T5-generated candidates (80 configuration-level evaluations), with the guard disabled or enabled. Spelling is disabled. Metrics use micro-averaged ERRANT-style token-span and replacement matching against a single reference.

| Metric | Basic T5 | Guarded T5 |
|---|---:|---:|
| True positives | 20 | 20 |
| False positives | 2 | 1 |
| False negatives | 10 | 10 |
| Precision | 90.91% | 95.24% |
| Recall | 66.67% | 66.67% |
| F0.5 | 84.75% | 87.72% |
| Exact-match accuracy | 77.50% | 77.50% |
| Correction success rate | 67.86% | 67.86% |
| Overcorrection rate | 0.00% | 0.00% |
| Correct controls preserved | 12/12 | 12/12 |

The guard improved precision by 4.33 percentage points and F0.5 by 2.97 percentage points, with unchanged recall and exact-match accuracy.

#### Category-level exact-match accuracy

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

Category scores are descriptive given the small sample sizes.

#### Guard effectiveness and failure analysis

The guard accepted 39 candidates and rejected one (E009, lexical_content_changed), preserving occupational information that basic T5 removed. The original article error remained. False-positive edits fell from two to one, with no reference-correct candidates rejected.

Both configurations preserved all 12 correct controls, so this experiment does not demonstrate a reduction in correct-control overcorrection. Nine sentences failed exact match in each configuration. Failure analysis covers missed errors, aspect changes, lexical meaning loss and word order limitations. A historical TinyLlama overcorrection example is reported separately, not included in formal T5 metrics.

#### Reproduce the formal evaluation

From the repository root, with the configured Python environment active:

```bash
python -m scripts.run_formal_evaluation
```

The runner verifies the frozen dataset fingerprint and refuses to overwrite existing structured formal results. Archive existing generated results before rerunning.

#### Evaluation verification and code quality

| Verification | Result |
|---|---|
| Dataset validation | PASS |
| Evidence consistency | 39/39 checks passed |
| Black and isort | PASS |
| Flake8 | Zero violations |
| Pylint (formal evaluation runner) | 9.88/10 |
| Combined regression tests | 178 passed, 2 xfailed (2.73 s) |
| Unexpected failures | 0 |
| Python compilation | PASS |

The two expected failures concern ambiguous noun number and negation scope. Remaining Pylint findings concern implicit string concatenation and local-variable count.

#### Formal evaluation evidence

- [Frozen evaluation dataset](evaluation/test_sentences.json)
- [Evaluation runner](scripts/run_formal_evaluation.py)
- [Consolidated evaluation report](results/evaluation/formal_evaluation_summary.md)
- [Failure and overcorrection analysis](results/evaluation/failure_analysis.md)
- [Configuration comparison](results/evaluation/configuration_comparison.csv)
- [Sentence-level results](results/evaluation/formal_evaluation_results.csv)
- [Detailed pipeline responses](results/evaluation/formal_evaluation_responses.json)
- [Machine-readable summary](results/evaluation/formal_evaluation_summary.json)
- [Execution report](results/evaluation/formal_evaluation_report.txt)
- [Dataset validation](results/evaluation/dataset_validation.txt)
- [Evidence verification](results/evaluation/evidence_verification.txt)
- [Combined regression results](results/evaluation/combined_regression_results.txt)

## 11. Limitations and analytical answers

- Small, overlapping development sets and single-reference exact match limit generalization claims.
- The model may miss grammatical errors; unchanged output does not prove correctness.
- ERRANT category ambiguity may affect label agreement.
- The guard does not guarantee semantic equivalence, particularly noun quantity, semantic roles and negation scope.
- Sentence-level processing lacks full document context.
- Spelling validation uses a synthetic dictionary; production suggestions require an appropriate dictionary.
- Input length is limited; model loading may require network access.
- Mock-based regression tests do not exercise actual model generation.
- Cross-platform dependency installation and dataset redistribution permissions for retained notebook examples remain to be reviewed.

Mandatory analytical answers: [Q1, Q2 and Q5 — Flask workflow, fetch/JSON and experimental limitations](docs/analytical_answers_q1_q2_q5.md); [Q3 — Transformer correction and contextual embeddings; Q4 — distinguishing valid and erroneous sentences](docs/analytical_answers_q3_q4.md).

### Application demonstration and report handover

See the [screenshot guide](results/screenshots/README.md) for figure captions and supporting evidence. Local execution and the supplementary BITS VM demonstration on 14 December 2026 were visually verified. The VM used Linux x86_64, Python 3.10.19, PyTorch 2.9.0 and CPU execution (CUDA unavailable). All five demonstration examples matched expected outputs; Firefox displayed four corrections and one unchanged control, and the Flask API returned the expected structured correction. These examples are not part of the formal unseen evaluation. No source changes were required. The VM package setup was verified for this demonstration only; the Mac-specific dependency freeze is not a universal Linux lockfile.

For report preparation, use the screenshot guide, both analytical answer documents, the formal evaluation summary and failure analysis. The nine VM screenshots were replaced with cropped versions; historical Git commits may still contain the original session URLs. The report and final submission remain separate deliverables.

## 12. Current status and remaining work

- [x] Dataset acquisition, conversion, preparation and integrity checks
- [x] Dataset analysis notebook
- [x] T5 and alternative model implementation and comparison
- [x] Retire TinyLlama from current inference interfaces
- [x] ERRANT classification and character-offset validation (one documented label disagreement)
- [x] Spelling safeguards and correction guard
- [x] Context-dependent correction and controlled overcorrection safeguards
- [x] Public correction interface, regression tests and consolidated results
- [x] Executed NLP engine notebook
- [x] Analytical answers Q3/Q4 and NLP integration documentation
- [x] Final NLP formatting, linting and repository verification
- [x] NLP implementation synchronized with main branch
- [x] Flask backend and REST API implementation
- [x] Automated API testing and actual inference verification
- [x] Backend formatting, linting and dependency updates
- [x] HTML/CSS/JavaScript frontend implementation
- [x] Formal unseen evaluation and failure analysis
- [x] End-to-end application verification (local and BITS VM)
- [x] Analytical answers Q1, Q2 and Q5
- [x] Screenshot capture and documentation (11 local, 9 BITS VM)
- [x] Replace VM screenshots with cropped versions (all nine replacement blobs verified)
- [ ] Consolidated technical report and final submission

## 13. References

- [Document-level grammatical error correction corpus and tools](https://github.com/chrisjbryant/doc-gec)
- [ERRANT](https://github.com/chrisjbryant/errant)
- [Pretrained T5 grammar correction model](https://huggingface.co/vennify/t5-base-grammar-correction)
- [Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct)
- [Ollama](https://ollama.com/)
- Course webinars on grammar correction, spelling correction and LLM-based spelling/grammar correction (November 2026).

Dataset and pretrained model usage remain subject to their respective licences.
