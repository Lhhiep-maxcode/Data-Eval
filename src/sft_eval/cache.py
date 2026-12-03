from __future__ import annotations

import sqlite3
from pathlib import Path

from .data import canonical, digest

CACHE_VERSION = "sft-eval-v2"


class Cache:
    """Successful results only; each write is its own durable checkpoint."""

    def __init__(self, path: Path, enabled: bool = True):
        self.connection = None
        self.hits = 0
        self.misses = 0
        if enabled:
            path.parent.mkdir(parents=True, exist_ok=True)
            self.connection = sqlite3.connect(path, timeout=30)
            self.connection.execute("PRAGMA journal_mode=WAL")
            self.connection.execute(
                "CREATE TABLE IF NOT EXISTS results (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
            )

    @staticmethod
    def key(namespace: str, value: object) -> str:
        return digest([CACHE_VERSION, namespace, value])

    def get(self, key: str):
        import json

        row = None
        if self.connection:
            row = self.connection.execute(
                "SELECT value FROM results WHERE key=?", (key,)
            ).fetchone()
        if row is not None:
            self.hits += 1
            return json.loads(row[0])
        self.misses += 1
        return None

    def set(self, key: str, value: object):
        if self.connection:
            with self.connection:
                self.connection.execute(
                    "INSERT OR REPLACE INTO results VALUES (?, ?)", (key, canonical(value))
                )

    def close(self):
        if self.connection:
            self.connection.close()
