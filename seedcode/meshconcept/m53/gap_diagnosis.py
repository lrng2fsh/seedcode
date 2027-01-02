"""Knowledge-gap diagnosis distinguishing ten causes before creating new concepts."""
from __future__ import annotations

from typing import Any, Mapping, Sequence

from seedcode.meshconcept.m52.baseline_registry import _dev_accuracy

DIAGNOSES = (
    "missing_concept", "incorrect_routing",
    "existing_concept_insufficient_training", "incorrect_composition",
    "context_mismatch", "conflicting_observations", "measurement_noise",
    "insufficient_observations", "unidentifiable_relationship",
    "out_of_distribution_input",
)


def diagnose_gap(public: Mapping[str, Any], registry=None, *,
                 identifiability: Mapping[str, Any] | None = None,
                 route_result: Mapping[str, Any] | None = None,
                 threshold: float = 0.85,
                 probe_composition: bool = True) -> dict[str, Any]:
    kind = str(public["kind"])
    rows = list(public.get("validation_rows") or public.get("dev_rows") or [])
    tol = float(public.get("tolerance", 0.05))
    target = threshold if kind == "categorical" else min(0.80, threshold)
    ident = identifiability or {}
    status = str(ident.get("status", "identifiable"))
    evidence: dict[str, Any] = {"identifiability_status": status}
    # Identifiability-related categories take precedence when evidence is deficient.
    if status == "out_of_distribution_input":
        return {"diagnosis": "out_of_distribution_input", "evidence": evidence,
                "recommended_action": "ABSTAIN", "confidence": 0.95}
    if status == "insufficient_observations":
        return {"diagnosis": "insufficient_observations", "evidence": evidence,
                "recommended_action": "COLLECT_MORE_EVIDENCE", "confidence": 0.9}
    if status == "unidentifiable_relationship":
        return {"diagnosis": "unidentifiable_relationship", "evidence": evidence,
                "recommended_action": "ABSTAIN", "confidence": 0.9}
    if status == "conflicting_observations":
        if ident.get("recommendation") == "abstain":
            return {"diagnosis": "unidentifiable_relationship", "evidence": evidence,
                    "recommended_action": "ABSTAIN", "confidence": 0.85}
        return {"diagnosis": "conflicting_observations", "evidence": evidence,
                "recommended_action": "ADAPT", "confidence": 0.75}
    if status == "measurement_noise":
        return {"diagnosis": "measurement_noise", "evidence": evidence,
                "recommended_action": "DISCOVER_SYMBOLIC", "confidence": 0.75}
    concepts = registry.all() if registry is not None else []
    compatible = registry.schema_compatible(public) if registry is not None else []
    scores = {}
    for concept in compatible:
        scores[concept.concept_id] = concept.accuracy(rows) if rows else 0.0
    evidence["schema_compatible_scores"] = scores
    # Context mismatch: schema-compatible concepts exist but explicit context differs.
    if "context" in public:
        context_matches = [c for c in compatible if c.context == public.get("context")]
        if compatible and not context_matches:
            context_similar = [scores.get(c.concept_id, 0.0) for c in compatible]
            if not context_similar or max(context_similar) < target:
                return {"diagnosis": "context_mismatch", "evidence": evidence,
                        "recommended_action": "ADAPT", "confidence": 0.8}
    # Routing: another compatible concept fits while selected route does not.
    selected = (route_result or {}).get("selected_concept_id")
    if selected is not None and compatible:
        best_id = max(scores, key=lambda cid: scores[cid]) if scores else None
        selected_score = scores.get(selected, 0.0)
        if best_id is not None and best_id != selected and \
                scores.get(best_id, 0.0) >= target and selected_score < target:
            evidence.update({"selected": selected, "best_compatible": best_id,
                             "best_score": scores[best_id]})
            return {"diagnosis": "incorrect_routing", "evidence": evidence,
                    "recommended_action": "REUSE", "confidence": 0.9}
    # Existing concept with insufficient training: schema match but low validation.
    if compatible and scores:
        best_id = max(scores, key=lambda cid: scores[cid])
        if scores[best_id] < target:
            # Optional composition probe before deciding existing concept insufficient.
            comp = (registry.find_composition(public, threshold=target)
                    if (probe_composition and registry) else None)
            if comp is not None:
                evidence["composition_accuracy"] = comp["accuracy"]
                evidence["composition_sequence"] = comp["sequence"]
                return {"diagnosis": "incorrect_composition", "evidence": evidence,
                        "recommended_action": "COMPOSE", "confidence": 0.85}
            return {"diagnosis": "existing_concept_insufficient_training",
                    "evidence": {**evidence, "best_id": best_id,
                                 "best_score": scores[best_id]},
                    "recommended_action": "ADAPT", "confidence": 0.8}
        return {"diagnosis": "existing_concept_sufficient", "evidence": evidence,
                "recommended_action": "REUSE", "confidence": 0.8}
    # No schema-compatible concept: composition of compatible-kind concepts?
    if probe_composition and registry is not None and registry.enabled and registry.all():
        comp = registry.find_composition(public, threshold=target)
        if comp is not None:
            evidence["composition_accuracy"] = comp["accuracy"]
            evidence["composition_sequence"] = comp["sequence"]
            return {"diagnosis": "incorrect_composition", "evidence": evidence,
                    "recommended_action": "COMPOSE", "confidence": 0.85}
    # Missing concept when no existing concept can explain identifiable observations.
    evidence["registry_size"] = len(concepts)
    return {"diagnosis": "missing_concept", "evidence": evidence,
            "recommended_action": "DISCOVER_SYMBOLIC", "confidence": 0.8}
