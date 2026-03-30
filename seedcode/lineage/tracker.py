"""Lineage tracking and genealogy for SeedCode."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from seedcode.evolution.individual import Individual

logger = logging.getLogger(__name__)


class LineageTracker:
    """Track and query evolutionary lineage."""

    def __init__(self):
        self.records: dict[str, dict[str, Any]] = {}

    def add(self, individual: Individual) -> None:
        """Register an individual in the lineage."""
        self.records[individual.id] = individual.to_dict()

    def add_all(self, individuals: list[Individual]) -> None:
        for ind in individuals:
            self.add(ind)

    def get(self, ind_id: str) -> dict[str, Any] | None:
        return self.records.get(ind_id)

    def get_ancestors(self, ind_id: str) -> list[dict[str, Any]]:
        """Get all ancestors of an individual."""
        ancestors: list[dict[str, Any]] = []
        visited: set[str] = set()
        queue = [ind_id]
        while queue:
            current = queue.pop(0)
            if current in visited:
                continue
            visited.add(current)
            record = self.records.get(current)
            if record and current != ind_id:
                ancestors.append(record)
            if record:
                queue.extend(record.get("parent_ids", []))
        return ancestors

    def get_generation(self, gen: int) -> list[dict[str, Any]]:
        """Get all individuals from a specific generation."""
        return [r for r in self.records.values() if r.get("generation") == gen]

    def get_best(self, n: int = 1) -> list[dict[str, Any]]:
        """Get top-n individuals by fitness."""
        sorted_records = sorted(
            self.records.values(),
            key=lambda r: r.get("fitness_score", 0),
            reverse=True,
        )
        return sorted_records[:n]

    def build_dag(self) -> dict[str, list[str]]:
        """Build parent→child DAG for visualization."""
        dag: dict[str, list[str]] = {}
        for ind_id, record in self.records.items():
            for parent_id in record.get("parent_ids", []):
                dag.setdefault(parent_id, []).append(ind_id)
        return dag

    def export_json(self, path: str | Path) -> None:
        """Export full lineage to JSON."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(list(self.records.values()), f, indent=2)
        logger.info(f"Lineage exported to {path}")

    @classmethod
    def load_json(cls, path: str | Path) -> "LineageTracker":
        """Load lineage from JSON."""
        tracker = cls()
        with open(path) as f:
            records = json.load(f)
        for record in records:
            tracker.records[record["id"]] = record
        return tracker

    def summary(self) -> dict[str, Any]:
        """Generate lineage summary statistics."""
        if not self.records:
            return {"total": 0}
        generations = set(r.get("generation", 0) for r in self.records.values())
        scores = [r.get("fitness_score", 0) for r in self.records.values()]
        return {
            "total_individuals": len(self.records),
            "num_generations": len(generations),
            "best_fitness": max(scores),
            "avg_fitness": sum(scores) / len(scores),
            "worst_fitness": min(scores),
        }
