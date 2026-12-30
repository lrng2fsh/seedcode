"""Optional SQLite index for graph artifacts (authoritative data stays in manifests).

The index stores topology, tensor references (hashes/shapes/dtypes only), mutation
records and active pointers.  No scalar weight values are stored in SQLite.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Any

from seedcode.neural_graph.morphism import tensor_sha256
from seedcode.neural_graph.persistence import (
    GraphArtifactStore, _load_safetensors_file, verify_artifact,
)
from seedcode.neural_graph.schema import canonical_json, migrate_graph_dict


class ArtifactIndex:
    """Thin optional SQLite mirror of immutable artifact manifests."""

    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(str(self.db_path))
        self.connection.row_factory = sqlite3.Row
        self._create_tables()

    def _create_tables(self) -> None:
        self.connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS graph_versions (
                version_id TEXT PRIMARY KEY,
                manifest_sha256 TEXT NOT NULL,
                graph_sha256 TEXT NOT NULL,
                graph_schema_version TEXT NOT NULL,
                tensor_sha256 TEXT NOT NULL,
                tokenizer_sha256 TEXT NOT NULL,
                seed INTEGER NOT NULL,
                parent_version TEXT,
                implementation_commit TEXT NOT NULL,
                max_parameters INTEGER NOT NULL,
                manifest_path TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS graph_nodes (
                version_id TEXT NOT NULL,
                node_id TEXT NOT NULL,
                node_type TEXT NOT NULL,
                params_json TEXT NOT NULL,
                PRIMARY KEY (version_id, node_id)
            );
            CREATE TABLE IF NOT EXISTS graph_edges (
                version_id TEXT NOT NULL,
                edge_id TEXT NOT NULL,
                source TEXT NOT NULL,
                target TEXT NOT NULL,
                source_port TEXT NOT NULL,
                target_port TEXT NOT NULL,
                PRIMARY KEY (version_id, edge_id)
            );
            CREATE TABLE IF NOT EXISTS tensor_refs (
                version_id TEXT NOT NULL,
                tensor_name TEXT NOT NULL,
                tensor_sha256 TEXT NOT NULL,
                shape_json TEXT NOT NULL,
                dtype TEXT NOT NULL,
                tied_to TEXT,
                file_name TEXT NOT NULL,
                PRIMARY KEY (version_id, tensor_name)
            );
            CREATE TABLE IF NOT EXISTS mutation_records (
                version_id TEXT PRIMARY KEY,
                operation TEXT,
                record_sha256 TEXT NOT NULL,
                record_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS active_models (
                model_key TEXT PRIMARY KEY,
                version_id TEXT NOT NULL,
                manifest_sha256 TEXT NOT NULL
            );
            """
        )
        self.connection.commit()

    def close(self) -> None:
        self.connection.close()

    def __enter__(self) -> "ArtifactIndex":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def index_artifact(self, directory: str | Path, *,
                       manifest_path: str | None = None) -> dict[str, Any]:
        directory = Path(directory)
        manifest = verify_artifact(directory, verify_tensors=True)
        version_id = manifest["version_id"]
        graph = json.loads((directory / "graph.json").read_text(encoding="utf-8"))
        spec = migrate_graph_dict(graph, expected_sha256=manifest["graph_sha256"])
        stored_manifest_path = (manifest_path if manifest_path is not None
                                else str(directory / "manifest.json"))
        with self.connection:
            self.connection.execute(
                """
                INSERT OR REPLACE INTO graph_versions (
                    version_id, manifest_sha256, graph_sha256, graph_schema_version,
                    tensor_sha256, tokenizer_sha256, seed, parent_version,
                    implementation_commit, max_parameters, manifest_path
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (version_id, manifest["manifest_sha256"], manifest["graph_sha256"],
                 manifest["graph_schema_version"], manifest["tensor_sha256"],
                 manifest["tokenizer_sha256"], manifest["seed"],
                 manifest["parent_version"], manifest["implementation_commit"],
                 manifest["max_parameters"], stored_manifest_path),
            )
            self.connection.execute("DELETE FROM graph_nodes WHERE version_id = ?", (version_id,))
            self.connection.executemany(
                "INSERT INTO graph_nodes (version_id, node_id, node_type, params_json) "
                "VALUES (?, ?, ?, ?)",
                [(version_id, node.id, node.type, canonical_json(node.params_dict()))
                 for node in spec.nodes],
            )
            self.connection.execute("DELETE FROM graph_edges WHERE version_id = ?", (version_id,))
            self.connection.executemany(
                "INSERT INTO graph_edges (version_id, edge_id, source, target, "
                "source_port, target_port) VALUES (?, ?, ?, ?, ?, ?)",
                [(version_id, edge.id, edge.source, edge.target,
                  edge.source_port, edge.target_port) for edge in spec.edges],
            )
            self.connection.execute("DELETE FROM tensor_refs WHERE version_id = ?", (version_id,))
            tensors = _load_safetensors_file(directory / manifest["weights_file"], device="cpu")
            tied_sources = {child: source for child, source in manifest["tied_weight_keys"]}
            tensor_rows = []
            for name, tensor in sorted(tensors.items()):
                tensor_rows.append((
                    version_id, name, tensor_sha256(tensor),
                    canonical_json(list(tensor.shape)), str(tensor.dtype),
                    tied_sources.get(name), manifest["weights_file"]))
            for child, source in tied_sources.items():
                if source in tensors:
                    tensor = tensors[source]
                    tensor_rows.append((
                        version_id, child, tensor_sha256(tensor),
                        canonical_json(list(tensor.shape)), str(tensor.dtype),
                        source, manifest["weights_file"]))
            self.connection.executemany(
                "INSERT INTO tensor_refs (version_id, tensor_name, tensor_sha256, "
                "shape_json, dtype, tied_to, file_name) VALUES (?, ?, ?, ?, ?, ?, ?)",
                tensor_rows,
            )
            self.connection.execute("DELETE FROM mutation_records WHERE version_id = ?", (version_id,))
            if manifest["mutation"] is not None:
                record_json = canonical_json(manifest["mutation"])
                record_sha256 = hashlib.sha256(record_json.encode("utf-8")).hexdigest()
                self.connection.execute(
                    "INSERT INTO mutation_records (version_id, operation, record_sha256, "
                    "record_json) VALUES (?, ?, ?, ?)",
                    (version_id, manifest["mutation"].get("operation"),
                     record_sha256, record_json),
                )
        return manifest

    def index_store_version(self, store: GraphArtifactStore, version_id: str) -> dict[str, Any]:
        directory = store.version_path(version_id)
        relative_manifest = f"versions/{version_id}/manifest.json"
        return self.index_artifact(directory, manifest_path=relative_manifest)

    def record_active(self, model_key: str, store: GraphArtifactStore,
                      version_id: str) -> dict[str, Any]:
        manifest = store.verify(version_id, verify_tensors=True)
        with self.connection:
            self.connection.execute(
                "INSERT OR REPLACE INTO active_models (model_key, version_id, manifest_sha256) "
                "VALUES (?, ?, ?)",
                (model_key, version_id, manifest["manifest_sha256"]),
            )
        return manifest

    def active(self, model_key: str) -> dict[str, Any] | None:
        row = self.connection.execute(
            "SELECT model_key, version_id, manifest_sha256 FROM active_models WHERE model_key = ?",
            (model_key,)).fetchone()
        return dict(row) if row is not None else None

    def version(self, version_id: str) -> dict[str, Any] | None:
        row = self.connection.execute(
            "SELECT * FROM graph_versions WHERE version_id = ?", (version_id,)).fetchone()
        return dict(row) if row is not None else None

    def nodes(self, version_id: str) -> list[dict[str, Any]]:
        rows = self.connection.execute(
            "SELECT * FROM graph_nodes WHERE version_id = ? ORDER BY node_id",
            (version_id,)).fetchall()
        return [dict(row) for row in rows]

    def edges(self, version_id: str) -> list[dict[str, Any]]:
        rows = self.connection.execute(
            "SELECT * FROM graph_edges WHERE version_id = ? ORDER BY edge_id",
            (version_id,)).fetchall()
        return [dict(row) for row in rows]

    def tensor_refs(self, version_id: str) -> list[dict[str, Any]]:
        rows = self.connection.execute(
            "SELECT * FROM tensor_refs WHERE version_id = ? ORDER BY tensor_name",
            (version_id,)).fetchall()
        return [dict(row) for row in rows]

    def mutation(self, version_id: str) -> dict[str, Any] | None:
        row = self.connection.execute(
            "SELECT * FROM mutation_records WHERE version_id = ?", (version_id,)).fetchone()
        return dict(row) if row is not None else None
