"""Flask application for grammatical error detection and correction."""

from flask import Flask, jsonify, render_template, request

from src.nlp import correct_text

app = Flask(__name__)


@app.get("/")
def index():
    """Render the grammar correction web interface."""
    return render_template("index.html")


@app.post("/correct")
def correct():
    """Validate input and return grammatical corrections as JSON."""
    if not request.is_json:
        return jsonify({"error": "Content-Type must be application/json."}), 415

    data = request.get_json(silent=True)

    if not isinstance(data, dict):
        return jsonify({"error": "A valid JSON object is required."}), 400

    text = data.get("text")

    if not isinstance(text, str):
        return jsonify({"error": "The text field must be a string."}), 400

    if not text.strip():
        return jsonify({"error": "Input text cannot be empty."}), 400

    try:
        result = correct_text(text)
        return jsonify(result), 200

    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    except Exception:
        app.logger.exception("Grammar correction failed.")
        return jsonify({"error": "Grammar correction failed."}), 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
