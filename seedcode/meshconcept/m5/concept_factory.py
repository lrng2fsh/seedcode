"""Autonomous Concept Factory: candidate construction, training, selection validation and
representation selection from public discovery evidence only."""
from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

from seedcode.meshconcept.m4.hypotheses import Hypothesis
from seedcode.meshconcept.m5.candidate_training import (
    build_symbolic_candidate, train_hybrid_candidate, train_neural_candidate,
)
from seedcode.meshconcept.m5.compositional_concept import CompositionalConcept
from seedcode.meshconcept.m5.concept_interface import (
    BaseConcept, RepresentationType,
)
from seedcode.meshconcept.m5.hypothesis_expansion import expression_size, expression_variables
from seedcode.meshconcept.m5.representation_selector import (
    evaluate_concept_on_rows, make_selection_candidate, select_representation,
)
from seedcode.meshconcept.m5.symbolic_concept import SymbolicConcept


def _categorical_schema(names: Sequence[str]) -> dict[str, Any]:
    return {n: {"kind": "categorical", "values": [0, 1, 2, 3]} for n in names}


def _continuous_schema(names: Sequence[str], description=None) -> dict[str, Any]:
    out = {}
    for n in names:
        lo, hi = -2.0, 2.0
        if description is not None:
            try:
                spec = description.variable(n)
                lo = spec.get("lower", lo); hi = spec.get("upper", hi)
            except Exception:
                pass
        out[n] = {"kind": "continuous", "lower": lo, "upper": hi}
    return out


def compile_compositional_from_expression(expr: Mapping[str, Any], *, output: str,
                                          input_schema: Mapping[str, Any],
                                          output_schema: Mapping[str, Any]
                                          ) -> CompositionalConcept:
    children: dict[str, BaseConcept] = {}
    steps: list[dict[str, Any]] = []
    counter = [0]

    def build(node: Mapping[str, Any]) -> str:
        op = str(node["op"])
        if op == "var":
            return f"var:{node['name']}"
        if op == "const":
            cid = f"prim_const_{counter[0]}"; counter[0] += 1
            spec = {"kind": "m5_expression", "output": "out",
                    "expression": copy.deepcopy(dict(node))}
            child = SymbolicConcept(expression_kind="m5_expression",
                                    expression_spec=spec,
                                    input_schema={}, output_schema={"out": {"kind": "categorical", "values": [0, 1, 2, 3]}},
                                    concept_id=cid)
            children[cid] = child
            steps.append({"id": cid, "concept": cid, "inputs": {}})
            return f"node:{cid}"
        if op in ("addc", "mulc", "neg"):
            ref = build(node["arg"])
            cid = f"prim_{op}_{counter[0]}"; counter[0] += 1
            prim_expr = {"op": op, "arg": {"op": "var", "name": "a"}}
            if "k" in node:
                prim_expr["k"] = int(node["k"])
            child = SymbolicConcept(
                expression_kind="m5_expression",
                expression_spec={"kind": "m5_expression", "output": "out",
                                 "expression": prim_expr},
                input_schema={"a": {"kind": "categorical", "values": [0, 1, 2, 3]}},
                output_schema={"out": {"kind": "categorical", "values": [0, 1, 2, 3]}},
                concept_id=cid)
            children[cid] = child
            steps.append({"id": cid, "concept": cid, "inputs": {"a": ref}})
            return f"node:{cid}"
        if op in ("add", "sub", "mul"):
            ra = build(node["a"]); rb = build(node["b"])
            cid = f"prim_{op}_{counter[0]}"; counter[0] += 1
            prim_expr = {"op": op, "a": {"op": "var", "name": "a"},
                         "b": {"op": "var", "name": "b"}}
            child = SymbolicConcept(
                expression_kind="m5_expression",
                expression_spec={"kind": "m5_expression", "output": "out",
                                 "expression": prim_expr},
                input_schema={"a": {"kind": "categorical", "values": [0, 1, 2, 3]},
                              "b": {"kind": "categorical", "values": [0, 1, 2, 3]}},
                output_schema={"out": {"kind": "categorical", "values": [0, 1, 2, 3]}},
                concept_id=cid)
            children[cid] = child
            steps.append({"id": cid, "concept": cid, "inputs": {"a": ra, "b": rb}})
            return f"node:{cid}"
        if op == "gate":
            rt = build(node["then"]); re_ = build(node["else"])
            cid = f"prim_gate_{counter[0]}"; counter[0] += 1
            cond_var = str(node["var"])
            prim_expr = {"op": "gate", "var": "cond", "threshold": int(node["threshold"]),
                         "then": {"op": "var", "name": "a"},
                         "else": {"op": "var", "name": "b"}}
            child = SymbolicConcept(
                expression_kind="m5_expression",
                expression_spec={"kind": "m5_expression", "output": "out",
                                 "expression": prim_expr},
                input_schema={"a": {"kind": "categorical", "values": [0, 1, 2, 3]},
                              "b": {"kind": "categorical", "values": [0, 1, 2, 3]},
                              "cond": {"kind": "categorical", "values": [0, 1, 2, 3]}},
                output_schema={"out": {"kind": "categorical", "values": [0, 1, 2, 3]}},
                concept_id=cid)
            children[cid] = child
            steps.append({"id": cid, "concept": cid,
                          "inputs": {"a": rt, "b": re_, "cond": f"var:{cond_var}"}})
            return f"node:{cid}"
        raise ValueError(f"unsupported expression op: {op}")

    output_ref = build(expr)
    # CompositionalConcept expects a single final output variable; wrap final mapping with
    # an identity-like step if output reference is nested.
    comp = CompositionalConcept(
        children=children, steps=steps, output_var=output,
        input_schema=input_schema, output_schema=output_schema,
        concept_id=f"comp_{counter[0]}")
    comp.metadata["output_ref"] = output_ref
    return comp


@dataclass
class DiscoveryBundle:
    environment: str
    scenario_seed: int
    target_output: str
    input_vars: list[str]
    relation_kind: str
    relation_spec: dict[str, Any]
    observations: list[dict[str, Any]]
    description: Any = None
    context: dict[str, Any] = field(default_factory=dict)
    applicability_conditions: dict[str, Any] = field(default_factory=dict)
    related_concepts: list[str] = field(default_factory=list)
    existing_capability_report: dict[str, Any] = field(default_factory=dict)
    provenance: dict[str, Any] = field(default_factory=dict)


class ConceptFactory:
    def __init__(self, *, neural_steps: int = 140, hybrid_steps: int = 80,
                 hidden_dim: int = 24, device: str = "cpu", seed: int = 42,
                 max_model_params: int = 100000, max_candidates: int = 5,
                 tracker=None):
        self.neural_steps = int(neural_steps)
        self.hybrid_steps = int(hybrid_steps)
        self.hidden_dim = int(hidden_dim)
        self.device = str(device)
        self.seed = int(seed)
        self.max_model_params = int(max_model_params)
        self.max_candidates = int(max_candidates)
        self.tracker = tracker
        self.history: list[dict[str, Any]] = []

    def _split_rows(self, observations: Sequence[Mapping[str, Any]],
                    selection_rows: Sequence[Mapping[str, Any]] | None
                    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        rows = [dict(r) for r in observations]
        if selection_rows is not None and len(selection_rows) > 0:
            return rows, [dict(r) for r in selection_rows]
        if len(rows) >= 8:
            selection = [row for i, row in enumerate(rows) if i % 4 == 0]
            training = [row for i, row in enumerate(rows) if i % 4 != 0]
            return training, selection
        return rows, rows

    def _input_schema(self, input_vars: Sequence[str], discovery: DiscoveryBundle) -> dict:
        desc = discovery.description
        if desc is not None and getattr(desc, "schema", None) == "continuous":
            return _continuous_schema(input_vars, desc)
        if desc is not None:
            out = {}
            for name in input_vars:
                try:
                    spec = desc.variable(name)
                    out[name] = {"kind": spec.get("kind", "categorical"),
                                 "values": spec.get("values", [0, 1, 2, 3])}
                except Exception:
                    out[name] = {"kind": "categorical", "values": [0, 1, 2, 3]}
            return out
        return _categorical_schema(input_vars)

    def _output_schema(self, target: str, discovery: DiscoveryBundle) -> dict:
        desc = discovery.description
        if desc is not None:
            try:
                spec = desc.variable(target)
                return {target: {"kind": spec.get("kind", "categorical"),
                                 "values": spec.get("values", [0, 1, 2, 3])}}
            except Exception:
                pass
        # infer from relation spec / rows
        if discovery.relation_kind == "m4_hypothesis":
            kind = discovery.relation_spec.get("kind")
            if kind == "numeric":
                return {target: {"kind": "continuous"}}
        return {target: {"kind": "categorical", "values": [0, 1, 2, 3]}}

    def _simple_symbolic_fallback(self, input_schema: Mapping[str, Any],
                                  output_schema: Mapping[str, Any], target: str,
                                  training: Sequence[Mapping[str, Any]]
                                  ) -> SymbolicConcept:
        out_spec = output_schema[target]
        if out_spec.get("kind") == "categorical":
            values = list(out_spec.get("values", [0, 1, 2, 3]))
            vals = [r.get(target) for r in training if r.get(target) in values]
            best = max(values, key=lambda v: vals.count(v)) if vals else values[0]
            return SymbolicConcept(
                expression_kind="constant", expression_spec={"value": int(best)},
                input_schema=input_schema, output_schema=output_schema,
                metadata={"fallback": "constant_majority"})
        ys = np.asarray([float(r.get(target, 0.0)) for r in training], dtype=np.float64)
        inputs = list(input_schema.keys())
        if len(ys) >= len(inputs) + 2 and inputs:
            X = np.asarray([[1.0] + [float(r.get(k, 0.0)) for k in inputs]
                            for r in training], dtype=np.float64)
            try:
                coeffs, *_ = np.linalg.lstsq(X, ys, rcond=None)
                weights = {k: float(coeffs[i + 1]) for i, k in enumerate(inputs)}
                return SymbolicConcept(
                    expression_kind="linear",
                    expression_spec={"intercept": float(coeffs[0]), "weights": weights},
                    input_schema=input_schema, output_schema=output_schema,
                    metadata={"fallback": "linear_least_squares"})
            except Exception:
                pass
        return SymbolicConcept(
            expression_kind="constant", expression_spec={"value": float(ys.mean())
                                                          if len(ys) else 0.0},
            input_schema=input_schema, output_schema=output_schema,
            metadata={"fallback": "constant_mean"})

    def build_candidates(self, discovery: DiscoveryBundle, *,
                         selection_rows: Sequence[Mapping[str, Any]] | None = None,
                         related_concept: BaseConcept | None = None
                         ) -> dict[str, Any]:
        started = time.perf_counter()
        training_rows, sel_rows = self._split_rows(discovery.observations, selection_rows)
        input_schema = self._input_schema(discovery.input_vars, discovery)
        output_schema = self._output_schema(discovery.target_output, discovery)
        target = discovery.target_output
        candidates: list[Any] = []
        candidate_builders: dict[str, Any] = {}

        # 1. Symbolic candidate from discovery.
        symbolic: SymbolicConcept | None = None
        symbolic_info = {"training_seconds": 0.0}
        try:
            if discovery.relation_kind == "m4_hypothesis":
                spec = copy.deepcopy(discovery.relation_spec)
                # Use relation input variables actually required by spec.
                try:
                    hyp = Hypothesis(spec=spec)
                    needed = hyp.input_vars
                    if needed:
                        input_schema = self._input_schema(needed, discovery)
                except Exception:
                    pass
                symbolic, symbolic_info = build_symbolic_candidate(
                    expression_kind="m4_hypothesis", expression_spec=spec,
                    input_schema=input_schema, output_schema=output_schema)
            elif discovery.relation_kind == "m5_expression":
                expr = discovery.relation_spec.get("expression", discovery.relation_spec)
                needed = expression_variables(expr)
                if needed:
                    input_schema = self._input_schema(needed, discovery)
                symbolic, symbolic_info = build_symbolic_candidate(
                    expression_kind="m5_expression", expression_spec=discovery.relation_spec,
                    input_schema=input_schema, output_schema=output_schema)
        except Exception as exc:
            symbolic = None
            symbolic_info = {"error": str(exc)}
        if symbolic is not None:
            metrics = evaluate_concept_on_rows(symbolic, sel_rows, output_var=target)
            complexity = (expression_size(discovery.relation_spec.get("expression"))
                          if discovery.relation_kind == "m5_expression" else 4.0)
            candidates.append(make_selection_candidate(
                name="symbolic", concept=symbolic, validation_metrics=metrics,
                complexity=complexity, parameters=0,
                storage_bytes=len(str(symbolic.expression_spec)),
                training_cost_seconds=float(symbolic_info.get("training_seconds", 0.0)),
                training_history=symbolic_info.get("history", []),
                uncertainty=max(0.0, 1.0 - float(metrics.get("accuracy", 0.0))),
                extra={"expression": symbolic.expression_text(),
                       "expression_kind": symbolic.expression_kind}))
            candidate_builders["symbolic"] = symbolic

        # 2. Compositional candidate for compositional expressions.
        compositional: CompositionalConcept | None = None
        if discovery.relation_kind == "m5_expression" and discovery.relation_spec.get("expression"):
            try:
                expr = discovery.relation_spec["expression"]
                compositional = compile_compositional_from_expression(
                    expr, output=target, input_schema=input_schema,
                    output_schema=output_schema)
                metrics = evaluate_concept_on_rows(compositional, sel_rows,
                                                   output_var=target)
                candidates.append(make_selection_candidate(
                    name="compositional", concept=compositional,
                    validation_metrics=metrics,
                    complexity=float(expression_size(expr) + len(compositional.steps)),
                    parameters=0,
                    storage_bytes=sum(len(str(c.expression_spec))
                                      for c in compositional.children.values()),
                    training_cost_seconds=float(time.perf_counter() - started) * 0.05,
                    uncertainty=max(0.0, 1.0 - float(metrics.get("accuracy", 0.0))),
                    extra={"steps": len(compositional.steps),
                           "children": list(compositional.children.keys())}))
                candidate_builders["compositional"] = compositional
            except Exception:
                compositional = None

        # 3. Neural candidate.
        neural_info = {}
        try:
            neural, neural_info = train_neural_candidate(
                rows=training_rows, input_schema=input_schema,
                output_schema=output_schema, output_var=target,
                hidden_dim=self.hidden_dim, n_layers=2, steps=self.neural_steps,
                seed=self.seed, device=self.device,
                max_parameters=self.max_model_params, tracker=self.tracker)
            if related_concept is not None and \
                    getattr(related_concept, "representation_type", "") == \
                    RepresentationType.NEURAL.value:
                from seedcode.meshconcept.m5.candidate_training import related_weight_initialization
                try:
                    neural = related_weight_initialization(neural, related_concept)
                except Exception:
                    pass
            metrics = evaluate_concept_on_rows(neural, sel_rows, output_var=target)
            candidates.append(make_selection_candidate(
                name="neural", concept=neural, validation_metrics=metrics,
                complexity=float(max(1, int(neural_info.get("parameters", 1)))),
                parameters=int(neural_info.get("parameters", 0)),
                storage_bytes=int(4 * int(neural_info.get("parameters", 0)) * 2),
                training_cost_seconds=float(neural_info.get("training_seconds", 0.0)),
                training_history=neural_info.get("history", []),
                uncertainty=max(0.0, 1.0 - float(metrics.get("accuracy", 0.0))),
                extra={"training_steps": neural_info.get("training_steps"),
                       "examples_seen": neural_info.get("examples_seen")}))
            candidate_builders["neural"] = neural
        except Exception as exc:
            neural_info = {"error": str(exc)}

        # 4. Hybrid candidate (symbolic core from discovered relation or simple fallback).
        hybrid_info = {}
        try:
            core = symbolic or self._simple_symbolic_fallback(
                input_schema, output_schema, target, training_rows)
            hybrid, hybrid_info = train_hybrid_candidate(
                symbolic_core=core, rows=training_rows, output_var=target,
                hidden_dim=max(12, self.hidden_dim // 2), steps=self.hybrid_steps,
                seed=self.seed + 1, device=self.device, tracker=self.tracker)
            metrics = evaluate_concept_on_rows(hybrid, sel_rows, output_var=target)
            candidates.append(make_selection_candidate(
                name="hybrid", concept=hybrid, validation_metrics=metrics,
                complexity=float(10 + expression_size(getattr(core, "expression_spec", {})))
                if isinstance(getattr(core, "expression_spec", None), Mapping) and
                "op" in getattr(core, "expression_spec", {}) else 12.0,
                parameters=int(hybrid_info.get("parameters", 0)),
                storage_bytes=int(4 * int(hybrid_info.get("parameters", 0)) * 2),
                training_cost_seconds=float(hybrid_info.get("training_seconds", 0.0)),
                training_history=hybrid_info.get("history", []),
                uncertainty=max(0.0, 1.0 - float(metrics.get("accuracy", 0.0))),
                extra={"core_kind": getattr(core, "expression_kind", type(core).__name__)}))
            candidate_builders["hybrid"] = hybrid
        except Exception as exc:
            hybrid_info = {"error": str(exc)}

        if not candidates:
            fallback = self._simple_symbolic_fallback(input_schema, output_schema, target,
                                                      training_rows)
            metrics = evaluate_concept_on_rows(fallback, sel_rows, output_var=target)
            candidates.append(make_selection_candidate(
                name="symbolic", concept=fallback, validation_metrics=metrics,
                complexity=2.0, parameters=0, storage_bytes=len(str(fallback.expression_spec)),
                training_cost_seconds=0.0))
            candidate_builders["symbolic"] = fallback
        selection = select_representation(candidates)
        result = {
            "schema_version": "meshconcept-m5-factory-result-v1",
            "discovery_target": target, "input_schema": input_schema,
            "output_schema": output_schema,
            "selection": {k: v for k, v in selection.items() if k != "selected_concept"},
            "selected_name": selection["selected_name"],
            "selected_concept": selection["selected_concept"],
            "candidate_objects": candidate_builders,
            "selection_rows": sel_rows, "training_rows_count": len(training_rows),
            "selection_rows_count": len(sel_rows),
            "candidate_training_info": {
                "symbolic": symbolic_info, "neural": neural_info,
                "hybrid": hybrid_info},
            "factory_wall_seconds": float(time.perf_counter() - started),
            "used_hidden_information": False,
        }
        self.history.append({"selected": result["selected_name"],
                             "candidates": list(candidate_builders.keys()),
                             "wall_seconds": result["factory_wall_seconds"]})
        return result
