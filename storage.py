"""SQLite persistence and uploaded image management for prediction history."""

from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
UPLOADS_DIR = DATA_DIR / "uploads"
DB_PATH = DATA_DIR / "predictions.db"


def ensure_storage_dirs() -> None:
    """Create the data and uploads directories if they do not exist."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)


@contextmanager
def get_connection() -> Iterator[sqlite3.Connection]:
    """Yield a configured SQLite connection with row factory enabled."""
    ensure_storage_dirs()
    conn = sqlite3.connect(DB_PATH, timeout=15.0)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    """Initialize the predictions table if needed."""
    with get_connection() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                original_filename TEXT NOT NULL,
                stored_filename TEXT NOT NULL,
                model_key TEXT NOT NULL,
                model_name TEXT NOT NULL,
                crop_mode TEXT NOT NULL,
                width INTEGER NOT NULL,
                height INTEGER NOT NULL,
                top_label TEXT NOT NULL,
                top_synset TEXT NOT NULL,
                top_confidence REAL NOT NULL,
                inference_ms REAL NOT NULL,
                predictions_json TEXT NOT NULL,
                diagnostics_json TEXT NOT NULL
            );
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_predictions_created_at ON predictions(created_at DESC);"
        )


def save_image_file(jpeg_bytes: bytes) -> str:
    """Persist normalized JPEG image bytes under data/uploads and return filename."""
    ensure_storage_dirs()
    filename = f"{uuid.uuid4().hex}.jpg"
    target = UPLOADS_DIR / filename
    target.write_bytes(jpeg_bytes)
    return filename


def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": row["id"],
        "created_at": row["created_at"],
        "original_filename": row["original_filename"],
        "image_url": f"/media/{row['stored_filename']}",
        "stored_filename": row["stored_filename"],
        "model_key": row["model_key"],
        "model_name": row["model_name"],
        "crop_mode": row["crop_mode"],
        "width": row["width"],
        "height": row["height"],
        "top_label": row["top_label"],
        "top_synset": row["top_synset"],
        "top_confidence": row["top_confidence"],
        "top_confidence_pct": round(row["top_confidence"] * 100.0, 2),
        "inference_ms": row["inference_ms"],
        "predictions": json.loads(row["predictions_json"]),
        "diagnostics": json.loads(row["diagnostics_json"]),
    }


def save_prediction(
    *,
    original_filename: str,
    stored_filename: str,
    model_key: str,
    model_name: str,
    crop_mode: str,
    width: int,
    height: int,
    predictions: list[dict[str, Any]],
    diagnostics: dict[str, Any],
    inference_ms: float,
) -> dict[str, Any]:
    """Insert a completed prediction record and return its serialized representation."""
    top = predictions[0] if predictions else {"label": "Unknown", "synset_id": "", "confidence": 0.0}
    created_at = datetime.now(timezone.utc).isoformat()

    with get_connection() as conn:
        cursor = conn.execute(
            """
            INSERT INTO predictions (
                created_at,
                original_filename,
                stored_filename,
                model_key,
                model_name,
                crop_mode,
                width,
                height,
                top_label,
                top_synset,
                top_confidence,
                inference_ms,
                predictions_json,
                diagnostics_json
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                created_at,
                original_filename,
                stored_filename,
                model_key,
                model_name,
                crop_mode,
                int(width),
                int(height),
                str(top["label"]),
                str(top["synset_id"]),
                float(top["confidence"]),
                float(inference_ms),
                json.dumps(predictions),
                json.dumps(diagnostics),
            ),
        )
        new_id = cursor.lastrowid
        row = conn.execute("SELECT * FROM predictions WHERE id = ?;", (new_id,)).fetchone()
        assert row is not None
        return _row_to_dict(row)


def list_predictions(limit: int = 24, search: str | None = None) -> list[dict[str, Any]]:
    """Return recent prediction records ordered newest first."""
    safe_limit = max(1, min(int(limit), 100))
    with get_connection() as conn:
        if search and search.strip():
            term = f"%{search.strip()}%"
            rows = conn.execute(
                """
                SELECT * FROM predictions
                WHERE top_label LIKE ? OR original_filename LIKE ? OR model_name LIKE ?
                ORDER BY id DESC
                LIMIT ?;
                """,
                (term, term, term, safe_limit),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM predictions ORDER BY id DESC LIMIT ?;",
                (safe_limit,),
            ).fetchall()
    return [_row_to_dict(r) for r in rows]


def get_prediction(item_id: int) -> dict[str, Any] | None:
    """Fetch a single prediction record by ID."""
    with get_connection() as conn:
        row = conn.execute("SELECT * FROM predictions WHERE id = ?;", (item_id,)).fetchone()
    return _row_to_dict(row) if row is not None else None


def _remove_upload_file(stored_filename: str) -> None:
    if not stored_filename:
        return
    candidate = (UPLOADS_DIR / stored_filename).resolve()
    uploads_root = UPLOADS_DIR.resolve()
    if candidate.parent == uploads_root and candidate.is_file():
        candidate.unlink(missing_ok=True)


def delete_prediction(item_id: int) -> bool:
    """Delete a prediction record and its stored image file."""
    with get_connection() as conn:
        row = conn.execute(
            "SELECT stored_filename FROM predictions WHERE id = ?;",
            (item_id,),
        ).fetchone()
        if row is None:
            return False
        conn.execute("DELETE FROM predictions WHERE id = ?;", (item_id,))
    _remove_upload_file(row["stored_filename"])
    return True


def clear_predictions() -> int:
    """Delete all prediction records and remove their stored image files."""
    with get_connection() as conn:
        rows = conn.execute("SELECT stored_filename FROM predictions;").fetchall()
        conn.execute("DELETE FROM predictions;")
    for row in rows:
        _remove_upload_file(row["stored_filename"])
    return len(rows)
