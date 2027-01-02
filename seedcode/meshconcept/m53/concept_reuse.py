"""Persistent concept registry, retrieval, adaptation, composition and duplicate control."""
from __future__ import annotations

import copy
import hashlib
import itertools
import json
import math
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .benchmark_families import public_view
from seedcode.meshconcept.m52.baseline_registry import _dev_accuracy, _scalar_prediction


class StoredConcept:
    def __init__(self, concept_id: str, model: Any, *, public: Mapping[str, Any],
                 expression: str, model_family: str, metadata: Mapping[str, Any] | None = None,
                 context: Any = None):
        self.concept_id = concept_id
        self.model = model
        self.kind = str(public["kind"])
        self.input_names = list(public["input_names"])
        self.output_name = str(public.get("output_name", "y"))
        self.input_schema = copy.deepcopy(public["input_schema"])
        self.output_schema = copy.deepcopy(public["output_schema"])
        self.tolerance = float(public.get("tolerance", 0.05))
        self.expression = str(expression)
        self.model_family = str(model_family)
        self.metadata = dict(metadata or {})
        self.context = copy.deepcopy(context)
        self.usage_count = 0
        self._table = None
        self._table_ready = False

    def _ensure_table(self) -> None:
        if self._table_ready:
            return
        self._table_ready = True
        if self.kind != "categorical" or len(self.input_names) > 2:
            return
        doms = []
        for name in self.input_names:
            spec = (self.input_schema or {}).get(name, {})
            if spec.get("kind") != "categorical":
                return
            doms.append([int(v) for v in spec.get("values", [0, 1, 2, 3])])
        table = {}
        try:
            import itertools
            for combo in itertools.product(*doms):
                row = {name: val for name, val in zip(self.input_names, combo)}
                p = _scalar_prediction(self.model, row)
                table[combo] = int(p)
            self._table = table
        except Exception:
            self._table = None

    def predict(self, row: Mapping[str, Any]) -> Any:
        self._ensure_table()
        if self._table is not None:
            try:
                key = tuple(int(row.get(n, 0)) for n in self.input_names)
                return self._table.get(key, 0)
            except (TypeError, ValueError):
                pass
        return _scalar_prediction(self.model, row)

    def predict_rows(self, rows: Sequence[Mapping[str, Any]]) -> list[Any]:
        if not self._table_ready:
            self._ensure_table()
        if self._table is not None:
            out = []
            for r in rows:
                try:
                    key = tuple(int(r.get(n, 0)) for n in self.input_names)
                    out.append(self._table.get(key, 0))
                except (TypeError, ValueError):
                    out.append(_scalar_prediction(self.model, r))
            return out
        return [self.predict(r) for r in rows]

    def accuracy(self, rows: Sequence[Mapping[str, Any]]) -> float:
        if not rows:
            return 0.0
        preds = self.predict_rows(rows)
        truth = [r["y"] for r in rows]
        from seedcode.meshconcept.m52.experiment_utils import accuracy_from
        return accuracy_from(preds, truth, self.kind, self.tolerance)

    def signature(self) -> dict[str, Any]:
        return {
            "concept_id": self.concept_id, "kind": self.kind,
            "input_names": self.input_names, "output_name": self.output_name,
            "expression": self.expression, "model_family": self.model_family,
            "context": self.context,
            "input_schema_fingerprint": hashlib.sha256(
                json.dumps(self.input_schema, sort_keys=True, default=str).encode()).hexdigest(),
        }

    def to_dict(self) -> dict[str, Any]:
        return {**self.signature(), "metadata": self.metadata,
                "usage_count": self.usage_count}


class ComposedConcept:
    def __init__(self, sequence: Sequence[StoredConcept],
                 bindings: Sequence[dict[str, Any]], kind: str):
        self.sequence = list(sequence)
        self.bindings = list(bindings)
        self.kind = kind

    def predict(self, row: Mapping[str, Any]) -> Any:
        current = copy.deepcopy(dict(row))
        value = None
        for index, concept in enumerate(self.sequence):
            binding = self.bindings[index] if index < len(self.bindings) else {}
            inp = {}
            for target_var, source in binding.items():
                if source == "__previous__":
                    inp[target_var] = value
                else:
                    inp[target_var] = row.get(source)
            # If no binding supplied, default first input from previous or row name.
            if not inp:
                if concept.input_names:
                    if value is not None and len(concept.input_names) == 1:
                        inp[concept.input_names[0]] = value
                    else:
                        inp[concept.input_names[0]] = row.get(concept.input_names[0])
            # Fill remaining inputs from row by same name.
            for name in concept.input_names:
                if name not in inp:
                    inp[name] = row.get(name)
            value = concept.predict(inp)
        return value


class RepeatedConcept:
    """Reusable abstraction applying a stored concept repeatedly without retraining."""
    def __init__(self, source: StoredConcept, depth: int):
        self.source = source
        self.depth = int(depth)
        self.kind = source.kind

    def predict(self, row: Mapping[str, Any]) -> Any:
        if hasattr(self, "_domain_mapping") and self.source.input_names:
            try:
                key = int(row.get(self.source.input_names[0], 0))
                return self._domain_mapping.get(key, 0)
            except (TypeError, ValueError):
                pass
        current = copy.deepcopy(dict(row))
        value = None
        for _ in range(max(1, self.depth)):
            inp = dict(current)
            if self.source.input_names:
                inp[self.source.input_names[0]] = value if value is not None else \
                    row.get(self.source.input_names[0])
            value = self.source.predict(inp)
            current[self.source.output_name] = value
        return value


class AdapterConcept:
    """Maps a stored concept output through an affine parameter shift for related tasks."""
    def __init__(self, source: StoredConcept, transform):
        self.source = source
        self.transform = transform
        self.kind = source.kind

    def predict(self, row: Mapping[str, Any]) -> Any:
        return self.transform(self.source.predict(row))


class ConceptRegistry:
    def __init__(self, workdir: str | Path | None = None,
                 *, enabled: bool = True):
        self.workdir = Path(workdir) if workdir else None
        self.enabled = bool(enabled)
        self.concepts: list[StoredConcept] = []
        self.duplicates_prevented = 0
        self.created = 0
        self._next_id = 1

    def all(self) -> list[StoredConcept]:
        return list(self.concepts)

    def get(self, concept_id: str) -> StoredConcept | None:
        return next((c for c in self.concepts if c.concept_id == concept_id), None)

    def schema_compatible(self, public: Mapping[str, Any]) -> list[StoredConcept]:
        names = set(public["input_names"])
        out = []
        for concept in self.concepts:
            if concept.kind != public["kind"]:
                continue
            if set(concept.input_names) == names and concept.output_name == str(
                    public.get("output_name", "y")):
                out.append(concept)
        return out

    def validate_rows(self, public: Mapping[str, Any]) -> list[dict[str, Any]]:
        rows = public.get("validation_rows") or public.get("dev_rows") or []
        return list(rows)

    def route(self, public: Mapping[str, Any]) -> dict[str, Any]:
        started = time.perf_counter()
        compatible = self.schema_compatible(public)
        rows = self.validate_rows(public)
        scores = {}
        for concept in compatible:
            scores[concept.concept_id] = concept.accuracy(rows) if rows else 0.0
        if not scores:
            return {"selected_concept_id": None, "scores": {},
                    "routing_seconds": time.perf_counter() - started,
                    "reason": "no_schema_compatible_concept"}
        selected = max(scores, key=lambda cid: (scores[cid], -self.get(cid).usage_count))
        concept = self.get(selected)
        if concept is not None:
            concept.usage_count += 1
        return {"selected_concept_id": selected, "scores": scores,
                "routing_seconds": time.perf_counter() - started,
                "selected_accuracy": scores[selected]}

    def find_duplicate(self, public: Mapping[str, Any], candidate_model) -> StoredConcept | None:
        rows = self.validate_rows(public)
        # Precompute candidate predictions via small categorical domain table when possible.
        candidate_table = None
        names = list(public.get("input_names") or [])
        if str(public.get("kind")) == "categorical":
            schema = public.get("input_schema") or {}
            doms = []
            valid_domain = True
            total = 1
            for name in names:
                spec = schema.get(name, {})
                if spec.get("kind") != "categorical":
                    valid_domain = False; break
                vals = [int(v) for v in spec.get("values", [0, 1, 2, 3])]
                doms.append(vals); total *= len(vals)
            if valid_domain and total <= 64:
                try:
                    candidate_table = {}
                    for combo in itertools.product(*doms):
                        row = {n: v for n, v in zip(names, combo)}
                        p = _scalar_prediction(candidate_model, row)
                        candidate_table[combo] = int(p)
                except Exception:
                    candidate_table = None
        for concept in self.schema_compatible(public):
            if concept.context != public.get("context"):
                continue
            try:
                preds_existing = concept.predict_rows(rows)
                if candidate_table is not None:
                    preds_new = [candidate_table.get(tuple(int(r.get(n, 0)) for n in names), 0)
                                 for r in rows]
                else:
                    preds_new = [_scalar_prediction(candidate_model, r) for r in rows]
            except Exception:
                continue
            if not rows:
                if concept.expression == str(getattr(candidate_model, "expression", "")):
                    return concept
                continue
            agree = 0
            for a, b in zip(preds_existing, preds_new):
                if concept.kind == "categorical":
                    agree += int(int(a) == int(b))
                else:
                    agree += int(abs(float(a) - float(b)) <= concept.tolerance)
            if agree / len(rows) >= 0.98:
                return concept
        return None

    def add(self, model, public: Mapping[str, Any], *, expression: str,
            model_family: str, metadata: Mapping[str, Any] | None = None,
            allow_duplicates: bool = False) -> tuple[str, bool, int]:
        if not self.enabled:
            return "unregistered", False, 0
        if not allow_duplicates:
            dup = self.find_duplicate(public, model)
            if dup is not None:
                self.duplicates_prevented += 1
                dup.usage_count += 1
                return dup.concept_id, False, self.duplicates_prevented
        cid = f"c_{self._next_id:05d}"
        self._next_id += 1
        concept = StoredConcept(cid, model, public=public, expression=expression,
                                model_family=model_family, metadata=metadata,
                                context=public.get("context"))
        self.concepts.append(concept)
        self.created += 1
        self.persist()
        return cid, True, self.duplicates_prevented

    def find_composition(self, public: Mapping[str, Any], *,
                         threshold: float | None = None,
                         max_pairs: int = 36) -> dict[str, Any] | None:
        """Search ordered compositions of stored concepts on permitted validation rows."""
        if not self.enabled or len(self.concepts) < 2:
            return None
        rows = self.validate_rows(public)
        if not rows:
            return None
        kind = public["kind"]
        tol = float(public.get("tolerance", 0.05))
        target_threshold = float(threshold if threshold is not None else
                                 (0.85 if kind == "categorical" else 0.80))
        from seedcode.meshconcept.m52.experiment_utils import accuracy_from
        pub_inputs = set(public.get("input_names", []))
        truth = [r["y"] for r in rows]
        best = None
        pairs_checked = 0
        # Only concepts whose inputs can be supplied from public row variables or one
        # previous output are eligible, bounding composition cost.
        first_candidates = [c for c in self.concepts
                            if c.kind == kind and
                            (len(c.input_names) == 1 and
                             c.input_names[0] in pub_inputs or
                             set(c.input_names) <= pub_inputs)]
        # Precompute categorical lookup tables once per concept/pattern for speed.
        def build_table(concept: StoredConcept):
            if kind != "categorical":
                return None
            doms = []
            for name in concept.input_names:
                spec = (concept.input_schema or {}).get(name, {})
                if spec.get("kind") != "categorical":
                    return None
                doms.append([int(v) for v in spec.get("values", [0, 1, 2, 3])])
            if len(doms) > 2:
                return None
            table = {}
            try:
                if len(doms) == 1:
                    for a in doms[0]:
                        table[(a,)] = int(concept.predict({concept.input_names[0]: a}))
                elif len(doms) == 2:
                    for a in doms[0]:
                        for b in doms[1]:
                            table[(a, b)] = int(concept.predict({
                                concept.input_names[0]: a,
                                concept.input_names[1]: b}))
            except Exception:
                return None
            return table
        second_tables = {id(c): build_table(c) for c in self.concepts}
        for first in first_candidates:
            if len(first.input_names) != 1:
                continue
            try:
                first_preds = [first.predict(r) for r in rows]
            except Exception:
                continue
            for second in self.concepts:
                if pairs_checked >= max_pairs:
                    break
                if second.kind != kind or len(second.input_names) not in (1, 2):
                    continue
                pairs_checked += 1
                patterns = []
                if len(second.input_names) == 1:
                    patterns.append({second.input_names[0]: "__previous__"})
                else:
                    for prev_pos in range(2):
                        binding = {}
                        for pos, name in enumerate(second.input_names):
                            binding[name] = "__previous__" if pos == prev_pos else name
                        patterns.append(binding)
                    for prev_pos in range(2):
                        for source_name in public.get("input_names", []):
                            binding = {name: "__previous__" if pos == prev_pos
                                       else source_name
                                       for pos, name in enumerate(second.input_names)}
                            if binding not in patterns:
                                patterns.append(binding)
                table = second_tables.get(id(second))
                for binding in patterns:
                    try:
                        preds = []
                        if table is not None:
                            for row, first_value in zip(rows, first_preds):
                                key_vals = []
                                for name in second.input_names:
                                    src = binding.get(name)
                                    key_vals.append(int(first_value if src == "__previous__"
                                                        else row.get(src, 0)))
                                preds.append(table.get(tuple(key_vals), 0))
                        else:
                            for row, first_value in zip(rows, first_preds):
                                inp = {}
                                for name in second.input_names:
                                    src = binding.get(name)
                                    inp[name] = first_value if src == "__previous__" \
                                        else row.get(src)
                                preds.append(second.predict(inp))
                        acc = accuracy_from(preds, truth, kind, tol)
                    except Exception:
                        continue
                    if acc >= target_threshold and (best is None or acc > best["accuracy"]):
                        composed = ComposedConcept(
                            [first, second],
                            [{first.input_names[0]: first.input_names[0]}, binding], kind)
                        best = {"model": composed, "accuracy": acc,
                                "sequence": [first.concept_id, second.concept_id],
                                "binding": binding, "pairs_checked": pairs_checked,
                                "expression": f"compose({first.expression},{second.expression})"}
                        return best
        return best

    def find_repeated_composition(self, public: Mapping[str, Any], *,
                                  max_depth: int = 20, threshold: float | None = None
                                  ) -> dict[str, Any] | None:
        if not self.enabled or not self.concepts:
            return None
        rows = self.validate_rows(public)
        if not rows:
            return None
        kind = public["kind"]
        # Repeated composition is only needed/applicable for single-input tasks;
        # skip expensive continuous repeated search unless categorical finite domain.
        if kind != "categorical":
            return None
        tol = float(public.get("tolerance", 0.05))
        target_threshold = float(threshold if threshold is not None else 0.85)
        inputs = list(public.get("input_names", []))
        if len(inputs) != 1:
            return None
        var = inputs[0]
        values = [int(r.get(var, 0)) for r in rows]
        truth = [int(r["y"]) for r in rows]
        schema_values = (public.get("input_schema") or {}).get(var, {}).get("values")
        domain = [int(v) for v in (schema_values or sorted({int(r.get(var, 0))
                                                            for r in rows}))]
        best = None
        paths_checked = 0
        for source in self.concepts:
            if source.kind != kind or len(source.input_names) != 1:
                continue
            if set(source.input_names) != set(inputs):
                continue
            # Precompute concept mapping on finite domain once, then compose numerically.
            try:
                mapping = {v: int(source.predict({source.input_names[0]: v})) for v in domain}
            except Exception:
                continue
            current = {v: v for v in domain}
            for depth in range(1, int(max_depth) + 1):
                paths_checked += 1
                current = {v: mapping.get(current[v], 0) for v in domain}
                correct = sum(1 for v, y in zip(values, truth)
                              if current.get(v, 0) == y)
                acc = correct / len(rows)
                if acc >= target_threshold:
                    repeated = RepeatedConcept(source, depth)
                    repeated._domain_mapping = current
                    candidate = {"model": repeated, "accuracy": acc, "depth": depth,
                                 "sequence": [source.concept_id],
                                 "pairs_checked": paths_checked,
                                 "expression": f"compose_repeat({source.expression},{depth})"}
                    if best is None or acc > best["accuracy"]:
                        best = candidate
                    break
        return best

    def persist(self) -> None:
        if not self.workdir:
            return
        self.workdir.mkdir(parents=True, exist_ok=True)
        payload = {"schema_version": "meshconcept-m53-registry-v1",
                   "created": self.created,
                   "duplicates_prevented": self.duplicates_prevented,
                   "concepts": [c.to_dict() for c in self.concepts]}
        (self.workdir / "registry.json").write_text(
            json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
            encoding="utf-8")
