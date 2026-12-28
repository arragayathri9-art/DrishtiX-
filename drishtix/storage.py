"""DRISHTIX — Persistent storage (SQLite detection history & JSON settings)."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path
from typing import Any

from drishtix.config import DATA_DIR, DB_PATH, DEFAULT_SETTINGS, SETTINGS_PATH


def _ensure_data_dir() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)


def init_db(db_path: Path = DB_PATH) -> None:
    """Create the detection history table if it does not exist."""
    _ensure_data_dir()
    with closing(sqlite3.connect(db_path)) as conn:
        with conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS detections (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    object_name TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    position TEXT NOT NULL,
                    bbox_x1 INTEGER,
                    bbox_y1 INTEGER,
                    bbox_x2 INTEGER,
                    bbox_y2 INTEGER,
                    source TEXT DEFAULT 'webcam',
                    session_id TEXT
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_detections_ts ON detections(timestamp DESC)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_detections_obj ON detections(object_name)"
            )


def log_detections(
    detections: list[dict[str, Any]],
    source: str = "webcam",
    session_id: str | None = None,
    db_path: Path = DB_PATH,
) -> int:
    """Persist a batch of real detections to SQLite. Returns number of rows inserted."""
    if not detections:
        return 0
    init_db(db_path)
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    rows = []
    for det in detections:
        box = det.get("box", (None, None, None, None))
        rows.append(
            (
                det.get("timestamp", ts),
                str(det["label"]),
                float(det["confidence"]),
                str(det["position"]),
                int(box[0]) if box[0] is not None else None,
                int(box[1]) if box[1] is not None else None,
                int(box[2]) if box[2] is not None else None,
                int(box[3]) if box[3] is not None else None,
                source,
                session_id,
            )
        )
    with closing(sqlite3.connect(db_path)) as conn:
        with conn:
            conn.executemany(
                """
                INSERT INTO detections (
                    timestamp, object_name, confidence, position,
                    bbox_x1, bbox_y1, bbox_x2, bbox_y2, source, session_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
    return len(rows)


def fetch_history(
    limit: int = 500,
    object_filter: list[str] | None = None,
    position_filter: list[str] | None = None,
    min_confidence: float = 0.0,
    db_path: Path = DB_PATH,
) -> list[dict[str, Any]]:
    """Query detection history with optional filters, newest first."""
    init_db(db_path)
    query = (
        "SELECT id, timestamp, object_name, confidence, position, "
        "bbox_x1, bbox_y1, bbox_x2, bbox_y2, source, session_id "
        "FROM detections WHERE confidence >= ?"
    )
    params: list[Any] = [min_confidence]

    if object_filter:
        placeholders = ",".join("?" for _ in object_filter)
        query += f" AND object_name IN ({placeholders})"
        params.extend(object_filter)

    if position_filter:
        placeholders = ",".join("?" for _ in position_filter)
        query += f" AND position IN ({placeholders})"
        params.extend(position_filter)

    query += " ORDER BY id DESC LIMIT ?"
    params.append(limit)

    with closing(sqlite3.connect(db_path)) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(query, params).fetchall()
    return [dict(r) for r in rows]


def fetch_summary_stats(db_path: Path = DB_PATH) -> dict[str, Any]:
    """Return aggregate statistics from real logged detections."""
    init_db(db_path)
    with closing(sqlite3.connect(db_path)) as conn:
        conn.row_factory = sqlite3.Row
        total = conn.execute("SELECT COUNT(*) AS cnt FROM detections").fetchone()["cnt"]
        people_total = conn.execute(
            "SELECT COUNT(*) AS cnt FROM detections WHERE object_name = 'Person'"
        ).fetchone()["cnt"]
        avg_conf_row = conn.execute(
            "SELECT AVG(confidence) AS avg_c FROM detections"
        ).fetchone()
        avg_conf = float(avg_conf_row["avg_c"]) if avg_conf_row["avg_c"] is not None else 0.0
        latest_row = conn.execute(
            "SELECT timestamp, object_name, confidence, position "
            "FROM detections ORDER BY id DESC LIMIT 1"
        ).fetchone()
        by_object = [
            dict(r)
            for r in conn.execute(
                "SELECT object_name, COUNT(*) AS count, AVG(confidence) AS avg_confidence "
                "FROM detections GROUP BY object_name ORDER BY count DESC"
            ).fetchall()
        ]
        by_position = [
            dict(r)
            for r in conn.execute(
                "SELECT position, COUNT(*) AS count "
                "FROM detections GROUP BY position ORDER BY count DESC"
            ).fetchall()
        ]
        by_date = [
            dict(r)
            for r in conn.execute(
                "SELECT substr(timestamp, 1, 13) AS hour_bucket, COUNT(*) AS count "
                "FROM detections GROUP BY hour_bucket ORDER BY hour_bucket ASC LIMIT 72"
            ).fetchall()
        ]

    return {
        "total_detections": int(total),
        "people_detections": int(people_total),
        "avg_confidence": avg_conf,
        "latest": dict(latest_row) if latest_row else None,
        "by_object": by_object,
        "by_position": by_position,
        "by_time": by_date,
    }


def clear_history(db_path: Path = DB_PATH) -> int:
    """Clear all logged detection rows. Returns count removed."""
    init_db(db_path)
    with closing(sqlite3.connect(db_path)) as conn:
        with conn:
            cur = conn.execute("SELECT COUNT(*) FROM detections")
            count = int(cur.fetchone()[0])
            conn.execute("DELETE FROM detections")
    return count


def load_settings(settings_path: Path = SETTINGS_PATH) -> dict[str, Any]:
    """Load persisted settings merged with defaults."""
    settings = dict(DEFAULT_SETTINGS)
    if settings_path.exists():
        try:
            loaded = json.loads(settings_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                settings.update(loaded)
        except (OSError, json.JSONDecodeError):
            pass
    return settings


def save_settings(settings: dict[str, Any], settings_path: Path = SETTINGS_PATH) -> None:
    """Persist settings dictionary to JSON."""
    _ensure_data_dir()
    merged = dict(DEFAULT_SETTINGS)
    merged.update(settings)
    settings_path.write_text(json.dumps(merged, indent=2), encoding="utf-8")
