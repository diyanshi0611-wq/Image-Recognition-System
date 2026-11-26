"""Flask web application for the Image Recognition System."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import classifier
import cv2
import tensorflow as tf
from flask import Flask, jsonify, render_template, request, send_from_directory
from werkzeug.exceptions import HTTPException
from werkzeug.utils import secure_filename

import storage

ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"}
MAX_UPLOAD_BYTES = 16 * 1024 * 1024


def create_app(*, warm_model: bool = True) -> Flask:
    """Create and configure the Flask application instance."""
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES
    app.config["JSON_SORT_KEYS"] = False

    storage.init_db()
    if warm_model and os.environ.get("SKIP_WARMUP") != "1":
        classifier.warmup_default_model()

    @app.get("/")
    def index() -> str:
        return render_template("index.html")

    @app.get("/api/health")
    def health() -> Any:
        return jsonify(
            {
                "status": "ok",
                "tensorflow_version": tf.__version__,
                "opencv_version": cv2.__version__,
                "default_model": classifier.DEFAULT_MODEL_KEY,
                "models": classifier.list_models(),
            }
        )

    @app.get("/api/models")
    def models() -> Any:
        return jsonify({"models": classifier.list_models()})

    @app.post("/api/predict")
    def predict() -> Any:
        uploaded = request.files.get("image")
        if uploaded is None or not uploaded.filename:
            return jsonify({"error": "No image file provided. Choose or drop an image to classify."}), 400

        safe_name = secure_filename(uploaded.filename) or "capture.jpg"
        ext = Path(safe_name).suffix.lower()
        if ext and ext not in ALLOWED_EXTENSIONS:
            return (
                jsonify(
                    {
                        "error": (
                            f"Unsupported file type '{ext}'. "
                            "Please upload PNG, JPEG, WebP, BMP, or GIF."
                        )
                    }
                ),
                415,
            )

        image_bytes = uploaded.read()
        if not image_bytes:
            return jsonify({"error": "Uploaded image file is empty."}), 400

        model_key = request.form.get("model", classifier.DEFAULT_MODEL_KEY).strip()
        crop_mode = request.form.get("crop_mode", "center_crop").strip()
        save_history = request.form.get("save_history", "true").lower() != "false"

        try:
            top_k = int(request.form.get("top_k", "5"))
        except ValueError:
            top_k = 5

        try:
            result = classifier.classify_image(
                image_bytes,
                model_key=model_key,
                top_k=top_k,
                crop_mode=crop_mode,
                include_visuals=True,
            )
        except classifier.InvalidImageError as exc:
            return jsonify({"error": str(exc)}), 400
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400

        normalized_bytes = result.pop("_normalized_jpeg_bytes")

        history_entry = None
        if save_history:
            stored_filename = storage.save_image_file(normalized_bytes)
            history_entry = storage.save_prediction(
                original_filename=safe_name,
                stored_filename=stored_filename,
                model_key=result["model"]["key"],
                model_name=result["model"]["short_name"],
                crop_mode=result["crop_mode"],
                width=result["image_info"]["original_width"],
                height=result["image_info"]["original_height"],
                predictions=result["predictions"],
                diagnostics=result["diagnostics"],
                inference_ms=result["inference_ms"],
            )

        result["history_entry"] = history_entry
        return jsonify(result), 200

    @app.get("/api/history")
    def get_history() -> Any:
        limit = request.args.get("limit", default=24, type=int)
        query = request.args.get("q", default="", type=str)
        items = storage.list_predictions(limit=limit, search=query)
        return jsonify({"items": items, "count": len(items)})

    @app.get("/api/history/<int:item_id>")
    def get_history_item(item_id: int) -> Any:
        item = storage.get_prediction(item_id)
        if item is None:
            return jsonify({"error": "Prediction record not found."}), 404
        return jsonify(item)

    @app.delete("/api/history/<int:item_id>")
    def delete_history_item(item_id: int) -> Any:
        deleted = storage.delete_prediction(item_id)
        if not deleted:
            return jsonify({"error": "Prediction record not found."}), 404
        return jsonify({"deleted": True, "id": item_id})

    @app.delete("/api/history")
    def clear_history() -> Any:
        removed_count = storage.clear_predictions()
        return jsonify({"cleared": True, "removed_count": removed_count})

    @app.get("/media/<path:filename>")
    def serve_media(filename: str) -> Any:
        safe_name = secure_filename(filename)
        if not safe_name or safe_name != filename:
            return jsonify({"error": "Invalid media filename."}), 400
        return send_from_directory(storage.UPLOADS_DIR, safe_name, max_age=3600)

    @app.errorhandler(413)
    def payload_too_large(_err: HTTPException) -> Any:
        return jsonify({"error": "Image exceeds the 16 MB upload limit."}), 413

    @app.errorhandler(HTTPException)
    def handle_http_exception(err: HTTPException) -> Any:
        if request.path.startswith("/api/"):
            return jsonify({"error": err.description or "Request failed."}), err.code or 500
        return err

    @app.errorhandler(Exception)
    def handle_unexpected_exception(err: Exception) -> Any:
        app.logger.exception("Unhandled error during request: %s", err)
        if request.path.startswith("/api/"):
            return jsonify({"error": "Internal server error while processing image."}), 500
        return jsonify({"error": "Internal server error."}), 500

    return app


app = create_app(warm_model=os.environ.get("SKIP_WARMUP") != "1")

if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    debug = os.environ.get("FLASK_DEBUG", "0") == "1"
    app.run(host="127.0.0.1", port=port, debug=debug, threaded=True)
