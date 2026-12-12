
"use strict";

/* Grammar Correction Assistant — Group 160 */

const form = document.getElementById("grammar-form");
const inputText = document.getElementById("input-text");
const checkButton = document.getElementById("check-button");
const clearButton = document.getElementById("clear-button");

const loadingMessage = document.getElementById("loading-message");
const errorMessage = document.getElementById("error-message");

const outputSection = document.getElementById("output-section");
const summaryContainer = document.getElementById("summary");
const correctedText = document.getElementById("corrected-text");
const sentenceResults = document.getElementById("sentence-results");


/* DOM utilities */

function createElement(tag, className = "", text = "") {
    const element = document.createElement(tag);

    if (className) {
        element.className = className;
    }

    element.textContent = text;

    return element;
}


function showError(message) {
    errorMessage.textContent = message;
    errorMessage.hidden = false;
}


function hideError() {
    errorMessage.textContent = "";
    errorMessage.hidden = true;
}


function setLoading(isLoading) {
    loadingMessage.hidden = !isLoading;
    checkButton.disabled = isLoading;
    clearButton.disabled = isLoading;
    inputText.readOnly = isLoading;

    checkButton.textContent = isLoading
        ? "Checking..."
        : "Check Grammar";
}


function clearResults() {
    summaryContainer.replaceChildren();
    sentenceResults.replaceChildren();
    correctedText.textContent = "";
    outputSection.hidden = true;
}


/* Summary rendering */

function renderSummary(summary) {
    summaryContainer.replaceChildren();

    const statistics = [
        ["Sentences", summary.total_sentences],
        ["Corrected", summary.corrected_sentences],
        ["Unchanged", summary.unchanged_sentences],
        ["Errors", summary.total_errors],
        ["Rejected", summary.rejected_corrections]
    ];

    for (const [label, value] of statistics) {
        const card = createElement("div", "summary-card");

        card.append(
            createElement("span", "summary-value", String(value)),
            createElement("span", "summary-label", label)
        );

        summaryContainer.appendChild(card);
    }
}


/* Character-offset highlighting */

function getSortedEdits(sentence) {
    const length = Array.from(sentence.original).length;

    return [...sentence.errors]
        .filter(edit =>
            Number.isInteger(edit.start) &&
            Number.isInteger(edit.end) &&
            edit.start >= 0 &&
            edit.end >= edit.start &&
            edit.end <= length &&
            typeof edit.replacement === "string"
        )
        .sort((a, b) => a.start - b.start || a.end - b.end);
}


function renderHighlightedOriginal(sentence) {
    const paragraph = createElement("p", "sentence-text");
    const characters = Array.from(sentence.original);
    const edits = getSortedEdits(sentence);

    let cursor = 0;

    for (const edit of edits) {
        if (edit.start < cursor) {
            continue;
        }

        paragraph.append(
            document.createTextNode(
                characters.slice(cursor, edit.start).join("")
            )
        );

        if (edit.start === edit.end) {
            const marker = createElement(
                "span",
                "highlight-error",
                "∧"
            );

            marker.title = "Missing text: " + edit.replacement;
            paragraph.appendChild(marker);
        } else {
            paragraph.appendChild(
                createElement(
                    "span",
                    "highlight-error",
                    characters.slice(edit.start, edit.end).join("")
                )
            );
        }

        cursor = edit.end;
    }

    paragraph.append(
        document.createTextNode(
            characters.slice(cursor).join("")
        )
    );

    return paragraph;
}


function renderHighlightedCorrection(sentence) {
    const paragraph = createElement("p", "sentence-text");
    const original = Array.from(sentence.original);
    const corrected = Array.from(sentence.corrected);
    const edits = getSortedEdits(sentence);

    const segments = [];
    let cursor = 0;

    for (const edit of edits) {
        if (edit.start < cursor) {
            continue;
        }

        segments.push({
            text: original.slice(cursor, edit.start).join(""),
            highlighted: false
        });

        if (edit.replacement) {
            segments.push({
                text: edit.replacement,
                highlighted: true
            });
        }

        cursor = edit.end;
    }

    segments.push({
        text: original.slice(cursor).join(""),
        highlighted: false
    });

    const reconstructed = segments
        .map(segment => segment.text)
        .join("");

    /*
     * ERRANT token edits may not reconstruct the exact
     * corrected whitespace or punctuation.
     * Fall back to highlighting the changed middle region.
     */

    if (reconstructed !== sentence.corrected) {
        let prefix = 0;
        let suffix = 0;

        while (
            prefix < original.length &&
            prefix < corrected.length &&
            original[prefix] === corrected[prefix]
        ) {
            prefix++;
        }

        while (
            suffix < original.length - prefix &&
            suffix < corrected.length - prefix &&
            original[original.length - 1 - suffix] ===
                corrected[corrected.length - 1 - suffix]
        ) {
            suffix++;
        }

        paragraph.append(
            document.createTextNode(
                corrected.slice(0, prefix).join("")
            )
        );

        const changed = corrected
            .slice(prefix, corrected.length - suffix)
            .join("");

        if (changed) {
            paragraph.appendChild(
                createElement(
                    "span",
                    "highlight-correction",
                    changed
                )
            );
        }

        paragraph.append(
            document.createTextNode(
                corrected.slice(corrected.length - suffix).join("")
            )
        );

        return paragraph;
    }

    for (const segment of segments) {
        if (segment.highlighted) {
            paragraph.appendChild(
                createElement(
                    "span",
                    "highlight-correction",
                    segment.text
                )
            );
        } else {
            paragraph.append(
                document.createTextNode(segment.text)
            );
        }
    }

    return paragraph;
}


/* Sentence status */

function getSentenceStatus(sentence) {
    switch (sentence.status) {
        case "corrected":
            return ["Corrected", "status-corrected"];

        case "correction_rejected":
            return ["Correction rejected", "status-rejected"];

        case "unclassified_change":
            return ["Unclassified change", "status-unclassified"];

        default:
            return ["Unchanged", "status-unchanged"];
    }
}


/* Error explanations */

function renderErrors(sentence) {
    const container = createElement("div", "error-list");

    if (sentence.status === "correction_rejected") {
        container.appendChild(
            createElement(
                "p",
                "no-errors",
                "A proposed correction was rejected by the " +
                "correction guard. The original sentence was preserved."
            )
        );

        return container;
    }

    if (sentence.errors.length === 0) {
        const message = sentence.changed
            ? "A change was suggested, but no error was classified."
            : "No correction suggested.";

        container.appendChild(
            createElement("p", "no-errors", message)
        );

        return container;
    }

    for (const error of sentence.errors) {
        const item = createElement("div", "error-item");

        const incorrect = error.incorrect || "(missing text)";
        const replacement = error.replacement || "(remove text)";

        item.append(
            createElement(
                "span",
                "error-category",
                error.category
            ),
            createElement(
                "div",
                "",
                incorrect + " → " + replacement
            ),
            createElement(
                "p",
                "error-explanation",
                error.explanation
            )
        );

        container.appendChild(item);
    }

    return container;
}


/* Sentence result cards */

function renderSentence(sentence) {
    const card = createElement("article", "sentence-card");
    const header = createElement("div", "sentence-header");

    const [statusLabel, statusClass] =
        getSentenceStatus(sentence);

    header.append(
        createElement(
            "h3",
            "",
            "Sentence " + sentence.sentence_id
        ),
        createElement(
            "span",
            "status " + statusClass,
            statusLabel
        )
    );

    const comparison = createElement(
        "div",
        "sentence-comparison"
    );

    const originalBlock = createElement(
        "div",
        "sentence-block"
    );

    originalBlock.append(
        createElement(
            "span",
            "sentence-label",
            "Original sentence"
        ),
        renderHighlightedOriginal(sentence)
    );

    const correctedBlock = createElement(
        "div",
        "sentence-block"
    );

    correctedBlock.append(
        createElement(
            "span",
            "sentence-label",
            "Corrected sentence"
        ),
        renderHighlightedCorrection(sentence)
    );

    comparison.append(originalBlock, correctedBlock);

    card.append(
        header,
        comparison,
        renderErrors(sentence)
    );

    return card;
}


/* API response validation */

function isValidResponse(data) {
    if (
        !data ||
        typeof data.corrected_text !== "string" ||
        !data.summary ||
        !Array.isArray(data.results) ||
        data.results.length === 0
    ) {
        return false;
    }

    const summaryFields = [
        "total_sentences",
        "corrected_sentences",
        "unchanged_sentences",
        "total_errors",
        "rejected_corrections"
    ];

    return summaryFields.every(
        field =>
            Number.isInteger(data.summary[field]) &&
            data.summary[field] >= 0
    ) && data.results.every(
        sentence =>
            sentence &&
            typeof sentence.original === "string" &&
            typeof sentence.corrected === "string" &&
            Number.isInteger(sentence.sentence_id) &&
            typeof sentence.changed === "boolean" &&
            typeof sentence.status === "string" &&
            Array.isArray(sentence.errors) &&
            sentence.errors.every(
                edit =>
                    edit &&
                    typeof edit.category === "string" &&
                    typeof edit.incorrect === "string" &&
                    typeof edit.replacement === "string" &&
                    typeof edit.explanation === "string" &&
                    Number.isInteger(edit.start) &&
                    Number.isInteger(edit.end)
            )
    );
}


function renderResults(data) {
    renderSummary(data.summary);

    correctedText.textContent = data.corrected_text;
    sentenceResults.replaceChildren();

    for (const sentence of data.results) {
        sentenceResults.appendChild(
            renderSentence(sentence)
        );
    }

    outputSection.hidden = false;
}


/* Flask REST API integration */

form.addEventListener("submit", async event => {
    event.preventDefault();

    if (checkButton.disabled) {
        return;
    }

    hideError();
    clearResults();

    const text = inputText.value;

    if (!text.trim()) {
        showError("Please enter some text to check.");
        inputText.focus();
        return;
    }

    setLoading(true);

    try {
        const response = await fetch("/correct", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({ text })
        });

        let data;

        try {
            data = await response.json();
        } catch {
            throw new Error(
                "The server returned an invalid JSON response."
            );
        }

        if (!response.ok) {
            throw new Error(
                typeof data?.error === "string"
                    ? data.error
                    : "Grammar checking failed."
            );
        }

        if (!isValidResponse(data)) {
            throw new Error(
                "The server returned an unexpected response format."
            );
        }

        renderResults(data);

    } catch (error) {
        clearResults();

        if (error instanceof TypeError) {
            showError(
                "Unable to connect to the grammar correction server. " +
                "Please ensure Flask is running."
            );
        } else {
            showError(
                error.message || "An unexpected error occurred."
            );
        }

    } finally {
        setLoading(false);
    }
});


/* Clear input and output */

clearButton.addEventListener("click", () => {
    form.reset();
    clearResults();
    hideError();
    setLoading(false);
    inputText.focus();
});
