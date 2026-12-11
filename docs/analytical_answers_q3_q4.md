# Mandatory analytical questions — Q3 and Q4

Group 160 | NLP Applications | Utsav Lakshkar

## Q3. Explain how a pretrained Transformer-based model performs grammatical error correction. Discuss the role of contextual embeddings and sequence-to-sequence learning.

Our application uses `vennify/t5-base-grammar-correction`, a pretrained T5 encoder-decoder Transformer, exclusively for inference. No additional training or fine-tuning was performed. Grammar correction is formulated as a text-to-text task.

### Contextual embeddings

Unlike fixed word embeddings, contextual token representations depend on surrounding tokens. Encoder self-attention captures dependencies between words, including subject–verb agreement across intervening phrases. The following recorded development examples illustrate why isolated word replacement is insufficient:

| Original | Generated correction |
|---|---|
| The list of items are ready. | The list of items is ready. |
| The items on the list is ready. | The items on the list are ready. |

The grammatical subjects are respectively singular “list” and plural “items”. The model must account for sentence context rather than simply agreeing with the nearest noun.

### Sequence-to-sequence learning

During sequence-to-sequence training, the model learns to predict target tokens conditioned on the source sequence and preceding target tokens. For GEC, the source is the original sentence and the target is a corrected sentence. At inference, the encoder processes subword tokens and the decoder uses causal self-attention and encoder-decoder cross-attention to generate output autoregressively. This permits insertion, deletion, replacement and reordering rather than only fixed substitutions.

For example, the task-prefixed input `grammar: She go to college every day.` produces “She goes to college every day.”

### Implementation and evidence

Whitespace normalization preserves case and punctuation; spaCy segments sentences. T5 generates candidates using four beams, no sampling, a 512-token input limit including the prefix, and at most 512 new tokens. The guard checks candidates before ERRANT aligns accepted edits and assigns categories, offsets and explanations.

| Model | Exact matches (10 cases) | Mean inference latency |
|---|---:|---:|
| T5 | 8/10 | 231.4 ms |
| Qwen 2.5 3B | 8/10 | 386.3 ms |
| TinyLlama (historical) | 0/10 | 586.0 ms |

T5 was selected because it matched Qwen's exact-match accuracy with lower recorded latency in the local test environment. The extended development set achieved 18/24 exact matches, including 3/4 context-dependent cases. These observations demonstrate context-sensitive correction but do not prove generalization to unseen data or reveal the model's internal reasoning.

Evidence: [engine](../src/nlp/correction_engine.py), [model comparison](../results/nlp/consolidated_model_comparison.csv), [integrated results](../results/nlp/integrated_evaluation_results.csv), [executed notebook](../notebooks/02_nlp_engine.ipynb).

## Q4. How can your application distinguish between grammatically incorrect sentences and valid sentences that do not require correction?

The application combines candidate generation, original-candidate comparison, conservative safeguards and ERRANT edit classification. It does not use an independent binary grammaticality classifier.

If T5 returns the original normalized sentence unchanged, the pipeline retains it and reports no correction suggested. If the candidate differs, the guard checks numeric content, identifiers, protected tokens, negation terms, lexical content and the extent of modification. The default maximum edit ratio is 0.45, with exceptions for recognized grammatical inflections and word-order changes. Rejected candidates leave the original sentence intact.

ERRANT aligns the original and final accepted sentence, identifies edits and maps categories such as subject–verb agreement, tense, determiner, preposition, pronoun, word order and noun number. For example, “go” to “goes” in “She go to college every day.” is classified as R:VERB:SVA. ERRANT labels edits; it does not independently establish grammatical validity.

| Status | Meaning |
|---|---|
| corrected | Accepted change with classified edits |
| no_correction_suggested | Original sentence unchanged |
| correction_rejected | Candidate rejected by guard |
| unclassified_change | Accepted change without classified edits |

The has_error flag indicates accepted classified edits, not a definitive grammaticality judgment. A correct control such as “The students completed their assignments.” was preserved. In a controlled demonstration, changing “The cost is 500 rupees.” to “The cost is 600 rupees.” was rejected with numeric_content_changed.

### Experimental evidence

| Controlled guard metric | V1 | V2 |
|---|---:|---:|
| Correct decisions | 22/24 | 24/24 |
| Acceptable candidates accepted | 9/11 | 11/11 |
| Unsafe candidates rejected | 13/13 | 13/13 |
| False rejection rate | 18.18% | 0% |

| Actual T5 development evaluation | Basic | Guarded |
|---|---:|---:|
| Exact matches | 18/24 | 18/24 |
| Correct controls preserved | 7/7 | 7/7 |
| Overcorrection rate | 0% | 0% |

Both configurations used identical generated candidates. The guard accepted all 24 actual T5 candidates; consequently the observed accuracy and overcorrection rate did not improve. Controlled candidate tests establish specific safeguards, not universal semantic safety.

### Limitations

The model missed “He bought an university book.”, so unchanged output cannot prove grammatical correctness. It also proposed “She is reading books.” for “She is reading book.” rather than the reference “She is reading a book.”, and the guard accepted this potentially meaning-changing number edit. Negation counts do not establish preservation of negation scope. Both limitations are represented by expected-failure regression tests.

The hybrid design provides a practical, conservative distinction between suggested corrections and unchanged text, but independent unseen evaluation is needed to assess its generalization. The recorded development results do not replace the required formal evaluation of at least 30 unseen sentences.

Evidence: [guard](../src/nlp/correction_guard.py), [classifier](../src/nlp/error_classifier.py), [pipeline](../src/nlp/grammar_pipeline.py), [guard results](../results/nlp/guard_evaluation_summary.json), [integrated summary](../results/nlp/integrated_evaluation_summary.json), [regression results](../results/nlp/nlp_test_summary.json).
