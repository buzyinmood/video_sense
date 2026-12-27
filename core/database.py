"""SQLite storage for processed Video Sense AI runs."""

from contextlib import closing
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import sqlite3
import json


class VideoDatabase:
    """Lightweight SQLite store for saving and browsing video analysis history."""

    def __init__(self, db_path: str):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with closing(self._connect()) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS video_runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    original_duration REAL NOT NULL,
                    edited_duration REAL NOT NULL,
                    removed_duration REAL NOT NULL,
                    trim_mode TEXT NOT NULL,
                    predicted_genre TEXT,
                    genre_confidence REAL,
                    genre_scores_json TEXT,
                    summary_text TEXT,
                    highlights_json TEXT,
                    transcript_text TEXT,
                    edited_video_path TEXT
                )
                """
            )
            conn.commit()

    def save_run(self, record: Dict[str, Any]) -> int:
        """Insert a completed pipeline run and return its row id."""
        with closing(self._connect()) as conn:
            cur = conn.execute(
                """
                INSERT INTO video_runs (
                    created_at, filename, original_duration, edited_duration,
                    removed_duration, trim_mode, predicted_genre, genre_confidence,
                    genre_scores_json, summary_text, highlights_json,
                    transcript_text, edited_video_path
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    record.get("filename", "unknown.mp4"),
                    float(record.get("original_duration", 0.0)),
                    float(record.get("edited_duration", 0.0)),
                    float(record.get("removed_duration", 0.0)),
                    record.get("trim_mode", "Blank & Silent"),
                    record.get("predicted_genre"),
                    record.get("genre_confidence"),
                    json.dumps(record.get("genre_scores") or {}),
                    record.get("summary_text", ""),
                    json.dumps(record.get("highlights") or []),
                    record.get("transcript_text", ""),
                    record.get("edited_video_path", ""),
                ),
            )
            conn.commit()
            return int(cur.lastrowid)

    def list_runs(self, limit: int = 25) -> List[Dict[str, Any]]:
        """Return recent runs ordered newest first."""
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT * FROM video_runs ORDER BY id DESC LIMIT ?", (int(limit),)
            ).fetchall()
        results: List[Dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["genre_scores"] = json.loads(item.get("genre_scores_json") or "{}")
            item["highlights"] = json.loads(item.get("highlights_json") or "[]")
            results.append(item)
        return results

    def clear_runs(self) -> None:
        """Delete all saved history records."""
        with closing(self._connect()) as conn:
            conn.execute("DELETE FROM video_runs")
            conn.commit()
