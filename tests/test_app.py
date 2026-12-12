"""Tests for the Flask grammar correction API."""

from unittest.mock import patch

import pytest

from app import app


@pytest.fixture(name="client")
def flask_client():
    """Create a Flask test client."""
    app.config["TESTING"] = True

    with app.test_client() as test_client:
        yield test_client


@pytest.mark.parametrize(
    "text",
    [
        "She go to college every day.",
        "She go to college. He is a student.",
    ],
)
def test_valid_request(client, text):
    """Verify that valid text is forwarded to the NLP engine."""
    expected = {
        "original_text": text,
        "results": [],
    }

    with patch("app.correct_text", return_value=expected) as mock_correct:
        response = client.post("/correct", json={"text": text})

    assert response.status_code == 200
    assert response.is_json
    assert response.get_json() == expected
    mock_correct.assert_called_once_with(text)


@pytest.mark.parametrize(
    "payload",
    [
        {"text": ""},
        {"text": "   "},
        {},
        {"text": 123},
        {"text": None},
        {"text": ["sentence"]},
        ["sentence"],
    ],
)
def test_invalid_input(client, payload):
    """Reject invalid input without invoking the NLP engine."""
    with patch("app.correct_text") as mock_correct:
        response = client.post("/correct", json=payload)

    assert response.status_code == 400
    assert "error" in response.get_json()
    mock_correct.assert_not_called()


def test_malformed_json(client):
    """Reject malformed JSON requests."""
    with patch("app.correct_text") as mock_correct:
        response = client.post(
            "/correct",
            data='{"text":',
            content_type="application/json",
        )

    assert response.status_code == 400
    assert "error" in response.get_json()
    mock_correct.assert_not_called()


def test_invalid_content_type(client):
    """Reject requests without a JSON content type."""
    with patch("app.correct_text") as mock_correct:
        response = client.post(
            "/correct",
            data="She go to college.",
            content_type="text/plain",
        )

    assert response.status_code == 415
    assert "error" in response.get_json()
    mock_correct.assert_not_called()


def test_nlp_validation_error(client):
    """Return HTTP 400 for NLP input validation errors."""
    with patch(
        "app.correct_text",
        side_effect=ValueError("Input exceeds the token limit."),
    ):
        response = client.post(
            "/correct",
            json={"text": "Example sentence."},
        )

    assert response.status_code == 400
    assert response.get_json() == {"error": "Input exceeds the token limit."}


def test_nlp_processing_failure(client):
    """Return a safe error response when NLP processing fails."""
    with patch(
        "app.correct_text",
        side_effect=RuntimeError("Internal model failure."),
    ):
        response = client.post(
            "/correct",
            json={"text": "Example sentence."},
        )

    assert response.status_code == 500
    assert response.get_json() == {"error": "Grammar correction failed."}


def test_unsupported_method(client):
    """Reject GET requests to the correction endpoint."""
    response = client.get("/correct")

    assert response.status_code == 405


def test_index_page(client):
    """Verify that the grammar correction interface is rendered."""
    response = client.get("/")

    assert response.status_code == 200
    assert b"Grammar Correction Assistant" in response.data
    assert b"Check Grammar" in response.data
    assert b'id="input-text"' in response.data
    assert b'id="clear-button"' in response.data


def test_stylesheet_delivery(client):
    """Verify that the frontend stylesheet is served."""
    response = client.get("/static/style.css")

    assert response.status_code == 200
    assert response.mimetype == "text/css"
    assert b".highlight-error" in response.data
    assert b".highlight-correction" in response.data


def test_javascript_delivery(client):
    """Verify that the frontend JavaScript is served."""
    response = client.get("/static/script.js")

    assert response.status_code == 200
    assert response.mimetype in (
        "text/javascript",
        "application/javascript",
    )
    assert b'fetch("/correct"' in response.data
