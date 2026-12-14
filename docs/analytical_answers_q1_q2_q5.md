# Mandatory analytical questions — Q1, Q2 and Q5

Group 160 | NLP Applications | Assignment 1

## Q1. Explain how a Flask application communicates with an NLP model to perform grammar error correction. Describe the request-response workflow.

Flask acts as the HTTP interface to the NLP pipeline, not as the correction model itself. The browser sends a POST request to /correct with a JSON object containing a text string. In app.py, Flask checks the JSON content type, parses the object, and validates that text is a non-empty string. Invalid input receives HTTP 400 (or 415 for a non-JSON content type).

For valid input, Flask calls src.nlp.correct_text in the same Python process. The cached pipeline normalizes whitespace and splits the text into sentences using spaCy. The pretrained T5 encoder-decoder generates a candidate for each sentence using the grammar: prefix and beam search. The correction guard checks for potentially unsafe changes, including numeric, lexical and protected-token changes; rejected candidates leave the original sentence intact. ERRANT classifies accepted edits by comparing the original and corrected sentence, and the pipeline constructs character offsets, explanations, sentence statuses and aggregate counts. This is pretrained inference, not training or fine-tuning.

Flask serializes the result with jsonify and returns HTTP 200. Unexpected processing exceptions receive a generic HTTP 500 response. The frontend renders the returned data. For example, the actual VM API request for “She go to college every day.” returned “She goes to college every day.”, ERRANT R:VERB:SVA, offsets 4–6, and guard acceptance with reason grammatical_inflection. The model is initialized lazily and reused within the process.

## Q2. Explain the role of JavaScript fetch() in communicating with the Flask REST API. Why is JSON used for exchanging information between the frontend and backend?

The browser's fetch() API makes asynchronous HTTP requests without reloading the page. In static/script.js the form submission sends fetch("/correct", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({text})}). The frontend validates empty input, displays a loading state, and temporarily disables the controls. It parses the response as JSON, checks HTTP success and expected response structure, and renders sentence cards, summaries, highlights, categories and explanations. Network errors, invalid JSON and unexpected responses produce user-facing messages. Clear resets input and output.

JSON is a language-independent structured text format supported natively by JavaScript and Python. It represents nested objects, arrays, strings, numbers and booleans, allowing multiple sentences and multiple edits per sentence to be exchanged in one request. Flask parses JSON and jsonify serializes Python results. The frontend can use fields such as original, corrected, errors, start, end and guard rather than parsing unstructured prose. Character offsets refer to each normalized original sentence; the frontend uses them for highlights and renders user text safely using textContent. JSON itself does not guarantee validation or security, so both layers check inputs and response structure.

## Q5. Discuss three limitations of your application based on experimental results. Suggest appropriate improvements.

### 1. Missed errors and limited contextual generalization

On the 40-sentence held-out evaluation, both configurations obtained recall 0.666667 (20 true positives and 10 false negatives), with exact match 31/40 (77.5%). For example E001, “The quality of these products vary considerably.” remained unchanged despite the singular head noun requiring varies. Word-order exact match was only 1/4. A pretrained generator may fail to propose an edit when contextual dependencies are difficult. Improvements include targeted syntactic agreement checks, dependency-aware candidate generation, and domain-appropriate fine-tuning on licensed annotated examples, followed by evaluation on a separate held-out set. These improvements are proposed, not implemented.

### 2. Meaning preservation and guard trade-offs

For E009, “Ravi is an software engineer.”, basic T5 proposed “Ravi is an engineer.”, deleting occupational detail. The guard rejected it (lexical_content_changed), preserving meaning but leaving the article error. For E007, both configurations produced “They prepare for the conference.” instead of “They are preparing for the conference.”, changing aspect despite passing safeguards. The guard reduced false positives from 2 to 1 and improved precision from 0.909091 to 0.952381 and F0.5 from 0.847458 to 0.877193, but recall and exact match did not improve. Better semantic entailment checks, explicit tense/aspect and negation-scope checks, and edit-level rejection or alternative candidate selection could reduce meaning changes without discarding every valid edit in a sentence.

### 3. Overcorrection risk and limited evaluation coverage

Both final T5 configurations preserved all 12 correct controls (0/12 observed overcorrections). This is not proof of zero overcorrection in general. During earlier model selection, TinyLlama unnecessarily translated the correct control “The students completed their assignments.” into Spanish with a prefix, demonstrating the risk of unconstrained generation; it was rejected as a deployment model. The formal evaluation uses a small, single-reference dataset, so valid alternative corrections can be counted as non-exact. Improvements include more diverse correct controls, calibrated confidence or abstention, multiple reference corrections and human review of semantic preservation. Measure overcorrection separately on a larger held-out control set and compare precision, recall and F0.5 before and after any changes.

## Supporting evidence

- [Formal evaluation summary](../results/evaluation/formal_evaluation_summary.md)
- [Failure analysis](../results/evaluation/failure_analysis.md)
- [Historical TinyLlama baseline](../results/nlp/llm_baseline_results.csv)
- [Application screenshots](../results/screenshots/README.md)
- [Flask backend](../app.py)
- [JavaScript frontend](../static/script.js)

The VM examples are supplementary demonstrations and are not included in formal evaluation metrics.
