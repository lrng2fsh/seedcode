"""Knowledge-reuse helpers and transfer controls for M4 Stage G.

These functions construct prior hypotheses / prior observation sets from *public*
scientific memory or a frozen concept catalog.  They never inspect the target scenario's
hidden specification.  Whether a prior is related or unrelated is determined only by the
benchmark harness through which source episode supplied the memory; the investigator
itself treats all retrieved priors uniformly and must verify them against new external
evidence.
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

from seedcode.meshconcept.m4.hypotheses import Hypothesis
from seedcode.meshconcept.m4.observation import Observation
from seedcode.meshconcept.m4.scientific_memory import ScientificMemory

REUSE_VARIANTS = (
    "scratch", "existing_concept_composition", "related_concept_init",
    "unrelated_concept_init", "previous_experimental_memory", "related_plus_memory",
    "mesh_without_memory", "mesh_without_reuse", "complete_mesh",
)


def frozen_concept_composition_priors(description, *, limit: int = 12
                                      ) -> list[Hypothesis]:
    """Translate frozen M2.2/M2.3 local-role concept specs into M4 atomic priors.

    This is a *composition baseline* over the preserved concept catalog (not a hidden
    target oracle).  The old local-role rule types (boost/reduce/set) are mapped to the
    documented M4 primitive vocabulary using generic public variable names.
    """
    from seedcode.meshconcept.m22 import world as W22
    names = list(description.variable_names())
    if description.schema != "categorical":
        return []
    priors: list[Hypothesis] = []
    for spec in W22.catalog_concepts(250):
        target = f"v{int(spec.target_var)}"
        source = f"v{int(spec.source_var)}"
        if target not in names or source not in names:
            continue
        if spec.rule == "boost":
            prim = {"name": "gate_inc", "t": int(spec.threshold)}
        elif spec.rule == "reduce":
            prim = {"name": "gate_dec", "t": int(spec.threshold)}
        else:
            # set target to source when source >= threshold is approximated by a
            # gated-set primitive in the M4 vocabulary for composition initialization.
            prim = {"name": "gate_set", "t": int(spec.threshold),
                    "v": int(spec.threshold)}
        priors.append(Hypothesis(spec={
            "kind": "categorical", "template": "atomic", "output": target,
            "input_vars": [source], "primitive": prim,
        }, metadata={"provenance": "frozen_m22_concept_catalog_composition",
                     "source_concept": spec.name}))
        if len(priors) >= int(limit):
            break
    return priors


def variants_configuration(variant: str, *, memory: ScientificMemory | None,
                           description, source_priors: Sequence[Hypothesis] = (),
                           source_observations: Sequence[Observation] = (),
                           unrelated_priors: Sequence[Hypothesis] = ()) -> dict[str, Any]:
    """Return investigator configuration for a Stage G knowledge-reuse arm."""
    if variant not in REUSE_VARIANTS:
        raise ValueError(f"unknown reuse variant: {variant}")
    if variant == "scratch":
        return {"memory": None, "prior_hypotheses": [], "prior_observations": [],
                "use_memory_hypotheses": False, "use_memory_observations": False}
    if variant == "existing_concept_composition":
        return {"memory": None,
                "prior_hypotheses": frozen_concept_composition_priors(description),
                "prior_observations": [], "use_memory_hypotheses": False,
                "use_memory_observations": False}
    if variant == "related_concept_init":
        return {"memory": None, "prior_hypotheses": list(source_priors),
                "prior_observations": [], "use_memory_hypotheses": False,
                "use_memory_observations": False}
    if variant == "unrelated_concept_init":
        return {"memory": None, "prior_hypotheses": list(unrelated_priors),
                "prior_observations": [], "use_memory_hypotheses": False,
                "use_memory_observations": False}
    if variant == "previous_experimental_memory":
        return {"memory": None, "prior_hypotheses": [],
                "prior_observations": list(source_observations),
                "use_memory_hypotheses": False, "use_memory_observations": False}
    if variant == "related_plus_memory":
        return {"memory": memory, "prior_hypotheses": list(source_priors),
                "prior_observations": list(source_observations),
                "use_memory_hypotheses": True, "use_memory_observations": True}
    if variant == "mesh_without_memory":
        return {"memory": None, "prior_hypotheses": [], "prior_observations": [],
                "use_memory_hypotheses": False, "use_memory_observations": False}
    if variant == "mesh_without_reuse":
        return {"memory": memory, "prior_hypotheses": [], "prior_observations": [],
                "use_memory_hypotheses": False, "use_memory_observations": False}
    # complete_mesh
    return {"memory": memory, "prior_hypotheses": [],
            "prior_observations": [], "use_memory_hypotheses": True,
            "use_memory_observations": True}
