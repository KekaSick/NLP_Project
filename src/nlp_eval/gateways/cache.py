"""Content-addressed immutable SQLite cache for inference responses."""

import json
import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from nlp_eval.schemas import CostRecord


@dataclass(frozen=True)
class CachedInference:
    cache_key: str
    content: str
    reasoning_content: str | None
    raw_response: dict[str, Any]
    cost_record: CostRecord
    created_at_utc: datetime


class ResponseCache:
    """Immutable content-addressed SQLite store keyed by canonical cache_key."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS responses (
                    cache_key TEXT PRIMARY KEY,
                    content TEXT NOT NULL,
                    reasoning_content TEXT,
                    raw_response_json TEXT NOT NULL,
                    cost_record_json TEXT NOT NULL,
                    created_at_utc TEXT NOT NULL
                )
                """
            )

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path, timeout=30.0)

    def get(self, cache_key: str) -> CachedInference | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT cache_key, content, reasoning_content,
                       raw_response_json, cost_record_json, created_at_utc
                FROM responses
                WHERE cache_key = ?
                """,
                (cache_key,),
            ).fetchone()
        if row is None:
            return None
        return CachedInference(
            cache_key=row[0],
            content=row[1],
            reasoning_content=row[2],
            raw_response=json.loads(row[3]),
            cost_record=CostRecord.model_validate_json(row[4]),
            created_at_utc=datetime.fromisoformat(row[5]),
        )

    def put(self, item: CachedInference) -> None:
        """Persist a response immutably (never overwrites an existing cache key)."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO responses (
                    cache_key, content, reasoning_content,
                    raw_response_json, cost_record_json, created_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    item.cache_key,
                    item.content,
                    item.reasoning_content,
                    json.dumps(item.raw_response, ensure_ascii=False),
                    item.cost_record.model_dump_json(),
                    item.created_at_utc.astimezone(UTC).isoformat(),
                ),
            )
