"""SQLite experiment registry for SeedCode."""
from __future__ import annotations

import json
import sqlite3
import logging
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

SCHEMA = """
CREATE TABLE IF NOT EXISTS experiments (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    generation INTEGER DEFAULT 0,
    parent_ids TEXT DEFAULT '[]',
    config TEXT DEFAULT '{}',
    fitness_score REAL DEFAULT 0.0,
    eval_metrics TEXT DEFAULT '{}',
    mutation_history TEXT DEFAULT '[]',
    crossover_history TEXT DEFAULT '[]',
    artifact_path TEXT,
    created_at TEXT,
    tags TEXT DEFAULT '[]'
);
CREATE INDEX IF NOT EXISTS idx_generation ON experiments(generation);
CREATE INDEX IF NOT EXISTS idx_fitness ON experiments(fitness_score);
CREATE INDEX IF NOT EXISTS idx_name ON experiments(name);
"""


class ExperimentRegistry:
    """SQLite-backed experiment registry."""

    def __init__(self, db_path: str | Path = "outputs/registry.db"):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path))
        self.conn.row_factory = sqlite3.Row
        self._init_schema()
        logger.info(f"Registry opened: {self.db_path}")

    def _init_schema(self) -> None:
        self.conn.executescript(SCHEMA)
        self.conn.commit()

    def insert(self, record: dict[str, Any]) -> None:
        """Insert an individual/experiment record."""
        self.conn.execute(
            """INSERT OR REPLACE INTO experiments
               (id, name, generation, parent_ids, config, fitness_score,
                eval_metrics, mutation_history, crossover_history, artifact_path,
                created_at, tags)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                record["id"],
                record.get("config", {}).get("name", ""),
                record.get("generation", 0),
                json.dumps(record.get("parent_ids", [])),
                json.dumps(record.get("config", {})),
                record.get("fitness_score", 0.0),
                json.dumps(record.get("eval_metrics", {})),
                json.dumps(record.get("mutation_history", [])),
                json.dumps(record.get("crossover_history", [])),
                record.get("artifact_path"),
                record.get("created_at"),
                json.dumps(record.get("tags", [])),
            ),
        )
        self.conn.commit()

    def insert_many(self, records: list[dict[str, Any]]) -> None:
        for r in records:
            self.insert(r)

    def get(self, ind_id: str) -> Optional[dict[str, Any]]:
        row = self.conn.execute(
            "SELECT * FROM experiments WHERE id = ?", (ind_id,)
        ).fetchone()
        return self._row_to_dict(row) if row else None

    def get_generation(self, gen: int) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM experiments WHERE generation = ? ORDER BY fitness_score DESC",
            (gen,),
        ).fetchall()
        return [self._row_to_dict(r) for r in rows]

    def get_best(self, n: int = 10) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM experiments ORDER BY fitness_score DESC LIMIT ?", (n,)
        ).fetchall()
        return [self._row_to_dict(r) for r in rows]

    def search(self, min_fitness: float = 0.0, generation: Optional[int] = None) -> list[dict[str, Any]]:
        query = "SELECT * FROM experiments WHERE fitness_score >= ?"
        params: list[Any] = [min_fitness]
        if generation is not None:
            query += " AND generation = ?"
            params.append(generation)
        query += " ORDER BY fitness_score DESC"
        rows = self.conn.execute(query, params).fetchall()
        return [self._row_to_dict(r) for r in rows]

    def count(self) -> int:
        return self.conn.execute("SELECT COUNT(*) FROM experiments").fetchone()[0]

    def generations(self) -> list[int]:
        rows = self.conn.execute(
            "SELECT DISTINCT generation FROM experiments ORDER BY generation"
        ).fetchall()
        return [r[0] for r in rows]

    def stats(self) -> dict[str, Any]:
        row = self.conn.execute(
            """SELECT COUNT(*) as total,
                      COUNT(DISTINCT generation) as num_gens,
                      MAX(fitness_score) as best,
                      AVG(fitness_score) as avg,
                      MIN(fitness_score) as worst
               FROM experiments"""
        ).fetchone()
        return {
            "total": row[0], "num_generations": row[1],
            "best_fitness": row[2], "avg_fitness": row[3], "worst_fitness": row[4],
        }

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        for key in ("parent_ids", "config", "eval_metrics", "mutation_history", "crossover_history", "tags"):
            if key in d and isinstance(d[key], str):
                d[key] = json.loads(d[key])
        return d

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> "ExperimentRegistry":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()
