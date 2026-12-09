# NLP Applications — Assignment 1: Grammar Error Correction

**Course:** AIMLCZG519 — NLP Applications  
**Group:** 160  
**Status:** Work in progress — dataset preparation and model baselines completed; classification validation and integration pending.

## 1. Objective

Build a grammar error correction (GEC) application that identifies, classifies and corrects grammatical errors while preserving the original meaning and avoiding unnecessary edits. The planned application exposes a Flask API and a browser-based interface, supported by quantitative evaluation and a technical report.

Target error categories include subject–verb agreement, verb tense/aspect, articles/determiners, prepositions, pronoun agreement, word order and noun number.

## 2. Team responsibilities

| Member | Workstream |
|---|---|
| Utsav Lakshkar | Dataset preparation, NLP correction engine, error classification and correction safeguards |
| Akesh | Flask backend and API integration |
| Sandya | HTML/CSS/JavaScript frontend |
| Aparna | Formal evaluation and failure analysis |

These are assigned workstreams, not a claim that every member's deliverables are complete.

## 3. Repository structure

```text
.
├── README.md
├── requirements.txt
├── .gitignore
├── notebooks/
│   └── 01_dataset_analysis.ipynb
├── scripts/
│   ├── json_to_m2.py
│   ├── prepare_dataset.py
│   ├── run_t5_baseline.py
│   ├── run_llm_baseline.py
│   └── run_error_classification.py
├── src/nlp/
│   ├── __init__.py
│   ├── preprocessing.py
│   ├── correction_engine.py
│   ├── llm_corrector.py
│   ├── error_classifier.py
│   ├── spell_checker.py          # Pending
│   └── correction_guard.py      # Pending
├── results/nlp/
│   ├── t5_baseline_results.csv
│   ├── t5_baseline_summary.json
│   ├── llm_baseline_results.csv
│   ├── llm_baseline_summary.json
│   ├── qwen2_5_3b_baseline_results.csv
│   ├── qwen2_5_3b_baseline_summary.json
│   ├── error_classification_results.csv
│   └── error_classification_summary.json
├── tests/
│   └── test_nlp_engine.py        # Pending
└── wi+locness/                   # Dataset documentation and licences
```

Raw and processed dataset files, virtual environments and webinar reference materials are excluded from version control. Notebook outputs are retained for review.

## 4. Environment setup

Development environment: Apple M4 MacBook Air, 16 GB RAM, macOS 26.7.3 (ARM64), Python 3.11.18. T5 inference was executed using PyTorch MPS.

Core dependencies: PyTorch 2.15.0, Transformers 4.57.6, ERRANT 3.0.2, spaCy, English spaCy model, pandas, matplotlib, requests and Jupyter tooling.

From the repository root, using [uv](https://docs.astral.sh/uv/):

```bash
uv python install 3.11
uv venv --python 3.11 .venv311
source .venv311/bin/activate
uv pip install --python .venv311/bin/python -r requirements.txt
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

### Implemented components

| Component | Implementation |
|---|---|
| preprocessing.py | Whitespace normalization and spaCy sentence splitting |
| correction_engine.py | Pretrained T5 sequence-to-sequence inference |
| llm_corrector.py | Optional Ollama REST API correction backend |
| error_classifier.py | ERRANT edit alignment, readable categories and character offsets (validation pending) |

T5 uses vennify/t5-base-grammar-correction, beam search with four beams, deterministic decoding, a 512-token input limit and up to 512 generated tokens. Device selection supports CUDA, MPS and CPU. The model weights are downloaded on first use if not cached.

The optional Qwen backend uses qwen2.5:3b through Ollama's /api/generate endpoint, temperature 0, seed 42 and a 512-token generation budget. The prompt requests minimal English corrections, meaning preservation, unchanged correct sentences and no explanatory output. Prompt instructions alone are not a guarantee of compliance.

### Webinar adaptation

The November 2026 grammar correction webinar informed preprocessing and paired-text preparation. The spelling/grammar LLM webinar informed the Ollama request structure and correction function. Adaptations preserve case and punctuation, add timeouts and exception handling, and use a common correction interface. Webinar notebooks are not distributed in this repository. Dictionary-based spelling safeguards are planned, not yet implemented.

### Proposed final pipeline

Input → preprocessing → spelling safeguards → T5 correction → correction guard → ERRANT classification → structured API response.

Qwen remains an optional alternative, not a mandatory second inference step. Spelling safeguards, correction guard and end-to-end integration remain pending.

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

**Provisional selection:** T5 is the primary model because it matches Qwen's exact-match performance with lower mean latency and cleaner output on these cases. Qwen is retained for optional comparison. TinyLlama is retired from execution because of unwanted translation, prefixes, repetitive text and introduced errors.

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

Stop the foreground Ollama server with Control+C when no longer required.

### Model execution policy

Only qwen2.5:3b is allowed through the Ollama CLI runner and correction interfaces. The allowlist is validated before inference in the constructor and standalone function. TinyLlama is not an executable configuration; its CSV and JSON are historical evidence only. The llm_baseline output prefix is reserved to protect those results in the LLM runner. Do not download or execute the retired model.

The restrictions apply to current repository interfaces, not arbitrary external terminal commands or future code changes.

## 8. ERRANT classification

ERRANT aligns original and corrected sentences, identifies insertions, deletions and replacements, and maps linguistic labels to readable categories. Character offsets are intended to support frontend highlighting. ERRANT classifies proposed edits; it does not independently prove that a correction is valid or that unchanged text is correct.

Run the isolated gold-pair classification experiment (overwrites the current classification result files):

```bash
python scripts/run_error_classification.py
```

Latest recorded results: **5/8 passed (62.5%); character-offset validation failed.**

| Case | Expected | Observed |
|---|---|---|
| Subject–verb agreement | VERB:SVA | R:VERB:SVA — pass |
| Tense | VERB:TENSE | R:VERB:TENSE — pass |
| Article | DET | R:DET — pass |
| Preposition | PREP | R:PREP — pass |
| Pronoun | PRON | R:DET — investigate |
| Word order | WO | U:ADV; R:NOUN; M:OTHER — investigate |
| Noun number | NOUN:NUM | R:NOUN — investigate |
| Correct control | No edits | No edits — pass |

The word-order example also produces an insertion offset beyond the original string length. Tokenization and offset mapping must be corrected and retested before frontend integration. The current classifier is implemented but not fully validated.

## 9. Persisted experimental evidence

Each experiment saves individual predictions or edits in CSV and aggregate metrics in JSON under results/nlp/.

| Experiment | Detailed results | Summary |
|---|---|---|
| T5 | [CSV](results/nlp/t5_baseline_results.csv) | [JSON](results/nlp/t5_baseline_summary.json) |
| TinyLlama (historical) | [CSV](results/nlp/llm_baseline_results.csv) | [JSON](results/nlp/llm_baseline_summary.json) |
| Qwen | [CSV](results/nlp/qwen2_5_3b_baseline_results.csv) | [JSON](results/nlp/qwen2_5_3b_baseline_summary.json) |
| ERRANT | [CSV](results/nlp/error_classification_results.csv) | [JSON](results/nlp/error_classification_summary.json) |

Preserve baseline evidence when running new configurations. Use distinct output prefixes where supported. Formal team evaluation should remain separate from these development experiments.

## 10. Planned API and frontend integration

Proposed endpoint: POST /correct, with a JSON request containing text. The planned NLP interface is correct_text(text: str) -> dict.

Example request:

```json
{"text": "She go to college every day."}
```

Illustrative minimum response (planned, not yet implemented):

```json
{
  "results": [
    {
      "original": "She go to college every day.",
      "error_category": "Subject-verb agreement",
      "corrected": "She goes to college every day."
    }
  ]
}
```

The extended contract may include has_error and individual errors with incorrect text, replacement, character offsets, category and explanation. Finalize the contract with the backend and frontend owners before integration.

## 11. Formal evaluation plan (Task 4)

Evaluate at least 30 unseen sentences, including correct controls, across at least two configurations. Report precision, recall, F0.5 and an appropriate sentence-level metric (GLEU or exact match), analyze at least three failure cases and assess overcorrection. The formal evaluation is assigned to Aparna and is not represented by the ten-case baseline experiments.

## 12. Current status and remaining work

- [x] Dataset acquisition, conversion, structured preparation and integrity checks
- [x] Dataset analysis notebook
- [x] T5 and webinar-based Ollama correction implementations
- [x] Three-model development comparison and persistent results
- [x] Retire TinyLlama from current inference interfaces
- [x] Initial ERRANT implementation and recorded smoke test
- [ ] Resolve ERRANT category and character-offset failures
- [ ] Implement spelling safeguards and meaning-preserving correction guard
- [ ] Demonstrate context-dependent correction and overcorrection prevention
- [ ] Finalize correct_text interface and automated tests
- [ ] Integrate Flask API and frontend
- [ ] Complete formal unseen evaluation and consolidated comparison
- [ ] Complete NLP implementation notebook, technical report, screenshots and final submission

## 13. References

- [Document-level grammatical error correction corpus and tools](https://github.com/chrisjbryant/doc-gec)
- [ERRANT](https://github.com/chrisjbryant/errant)
- [Pretrained T5 grammar correction model](https://huggingface.co/vennify/t5-base-grammar-correction)
- [Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct)
- [Ollama](https://ollama.com/)
- Course webinars on grammar correction, spelling correction and LLM-based spelling/grammar correction (November 2026).

Dataset and pretrained model usage remain subject to their respective licences.
