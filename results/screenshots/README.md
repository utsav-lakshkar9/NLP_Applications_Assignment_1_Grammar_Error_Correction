# Application demonstration — screenshot guide

**Course:** AIMLCZG519 — NLP Applications | **Group:** 160  
**Local demonstration:** 12 December 2026

This guide is intended for Sandya's technical report preparation. All 11 local PNG files were visually reviewed at commit `68d6bab`. They cover ten demonstration scenarios. The screenshots show actual application outputs, not mockups.

## Screenshot index and suggested report captions

| Figure | Screenshot | Suggested caption and observed result |
|---|---|---|
| 1 | [01 — Initial interface](local/01_initial_interface.png) | Grammar Correction Assistant with text input, Check Grammar and Clear controls. |
| 2 | [02 — Multiple sentences](local/02_multiple_sentence_correction.png) | End-to-end correction of two sentences: go → goes and was → were; both classified as subject–verb agreement, with highlights and explanations. |
| 3a | [03a — Multiple categories, input](local/03_multiple_error_categories_a.png) | Four-sentence input and summary showing four corrected sentences, four classified errors and no rejected corrections. |
| 3b | [03b — Multiple categories, details](local/03_multiple_error_categories_b.png) | Four grammatical categories demonstrated: subject–verb agreement (have → has), articles/determiners (a → an), prepositions (in → on), and noun number (child → children). |
| 4 | [04 — Context-dependent correction](local/04_context_dependent_correction.png) | The list of items are → is; the items on the list is → are. Both corrections depend on the grammatical subject rather than the nearest noun. |
| 5 | [05 — Correct controls](local/05_correct_sentence_preservation.png) | All three grammatically correct sentences preserved; zero corrections, zero classified errors and zero rejections. |
| 6 | [06 — Guard rejection](local/06_guard_rejected_correction.png) | The guard rejects a proposed correction and preserves “Ravi is an software engineer.” The article error remains unresolved. |
| 7 | [07 — Empty input](local/07_empty_input_validation.png) | Client-side validation displays “Please enter some text to check.” |
| 8 | [08 — Connection error](local/08_backend_connection_error.png) | Application displays a user-friendly connection failure message. The screenshot demonstrates the displayed error, not the underlying cause. |
| 9 | [09 — Responsive interface](local/09_responsive_mobile_interface.png) | Mobile-width layout with wrapped heading, input, buttons and two-column result summary. Detailed correction output is below the captured viewport. |
| 10 | [10 — Flask REST API](local/10_flask_api_response.png) | POST /correct returns JSON with original and corrected sentence, ERRANT R:VERB:SVA, offsets 4–6, explanation and accepted guard decision. The beginning of the response is not fully visible. |

## Report placement

- **Frontend and integration:** Figures 1, 2, 3b and 9.
- **NLP implementation and advanced context requirement:** Figures 3b and 4.
- **Meaning preservation and limitations:** Figures 5 and 6.
- **Error handling:** Figures 7 and 8.
- **Flask API implementation:** Figure 10.

Use Figure 3a alongside 3b if the input needs to be shown explicitly; otherwise 3b is sufficient for the classification demonstration. Avoid duplicating figures across report sections; cross-reference them instead. Keep all original images in the repository and ensure captions and text remain readable in the exported report.

## Interpretation and supporting evidence

These demonstrations are qualitative examples, not an additional independent evaluation dataset. Some examples are reused from development or formal evaluation. Do not combine their counts with the formal metrics.

The guard rejection in Figure 6 reproduces the observed E009 outcome. The formal evaluation records the basic T5 candidate “Ravi is an engineer.” and rejection reason `lexical_content_changed`. The screenshot itself shows the rejection and preserved original, not the rejected candidate. The UI's zero classified errors means no accepted classified edits, not proof of grammatical correctness.

- [Formal evaluation summary](../evaluation/formal_evaluation_summary.md)
- [Failure and overcorrection analysis](../evaluation/failure_analysis.md)
- [Full backend smoke-test JSON](../backend/api_smoke_test.json)
- [Browser verification](../frontend/browser_verification.md)
- [Project README](../../README.md)

## Verification status

All ten planned local scenarios are represented and all 11 screenshots were accepted for report use. No mandatory retakes identified. This is a visual review of captured evidence, not a fresh execution of the application.

## Supplementary Prayogshala demonstration — 14 December 2026

The BITS NLP Applications VM ran the same application on Linux x86_64, using the existing Conda ml_env (Python 3.10.19, PyTorch 2.9.0+cu128, Transformers 4.57.6, spaCy 3.8.21, ERRANT 3.0.2, Flask 3.1.3, en_core_web_sm 3.8.0). CUDA was unavailable; CPU execution succeeded. The VM had 16 logical CPUs and 30 GiB RAM. No application source changes were needed. Firefox was used inside the VM.

| Evidence | Observed result |
|---|---|
| [11 — VM environment](prayogshala/11_vm_environment.png) | Linux, system resources, base Python 3.13.9 and unavailable NVIDIA driver. |
| [12 — Runtime environment](prayogshala/12_python_environment.png) | Activated Python 3.10.19 environment, runtime packages and ERRANT initialization verified. |
| [13 — CPU inference](prayogshala/13_cpu_model_inference.png) | Four correct edits and one unchanged control; processing times 1.006, 0.280, 0.188, 0.212 and 0.179 seconds. |
| [14a — Initial interface](prayogshala/14a_vm_initial_interface.png) | Flask application loaded in Firefox at localhost. |
| [14b — Correction summary](prayogshala/14b_vm_correction_summary.png) | Five sentences, four corrected, one unchanged, four errors, zero rejected. |
| [14c — Classification](prayogshala/14c_vm_error_classification.png) | Four categories with highlights and explanations. |
| [14d — Correct control](prayogshala/14d_vm_correct_sentence_preservation.png) | Correct sentence preserved. |
| [15a — REST API](prayogshala/15a_flask_api_response.png) | GET / HTTP 200 and POST /correct JSON showing T5, SVA classification and offsets 4–6. |
| [15b — Guard and summary](prayogshala/15b_flask_api_guard_and_summary.png) | Guard accepted grammatical_inflection, edit ratio 0.1429, one corrected sentence and one error. |

All nine captures were visually reviewed. These are supplementary demonstrations, not additional unseen evaluation or a controlled performance benchmark. The assignment does not explicitly require cloud execution or a video. For the report, use 12, 13, 14b and 15a/15b as supplementary evidence if space permits. Crop the outer remote-session browser toolbar before distributing images; do not expose session URLs or tokens.
