"""Information-flow, permitted-field and leakage-canary audit for M5.1.

This is a read-only audit plus executable canaries.  It cannot prove a
permission boundary on Windows when the discovery and evaluator identities are
the same OS user; that limitation is recorded explicitly.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Mapping

from seedcode.meshconcept.m4.observation import Observation
from seedcode.meshconcept.m5.environment_client import PUBLIC_COMMANDS
from seedcode.meshconcept.m5.world_model import ExpandableWorldModel


HIDDEN_FILES = (
    "seedcode/meshconcept/m5/environment_worker.py",
    "seedcode/meshconcept/m4/environments/hidden_specs.py",
    "seedcode/meshconcept/m4/environments/oracle.py",
)
EVALUATOR_ONLY_FIELDS = (
    "expected_answer", "expected_answer_variable", "target_concept_identity",
    "hidden_equation", "profile", "confirmation_seed", "evaluator_only_note",
    "ground_truth", "true_values", "scenario_profile", "hidden_spec",
)


class _CanaryConcept:
    input_schema = {"x": {"kind": "continuous"}}
    output_schema = {"y": {"kind": "continuous"}}

    def __init__(self):
        self.seen_inputs: list[dict[str, Any]] = []

    def predict(self, inputs: Mapping[str, Any]) -> dict[str, Any]:
        self.seen_inputs.append(copy.deepcopy(dict(inputs)))
        return {"y": inputs["x"] + 1}

    def manifest_fields(self) -> dict[str, Any]:
        return {"schema": "canary"}


class _Registry:
    def __init__(self, concept):
        self.concept = concept

    def get_concept(self, cid):
        return self.concept


class _Router:
    def route(self, query):
        return {"selected_concept_id": "canary"}


def _permitted_field_canary() -> dict[str, Any]:
    concept = _CanaryConcept()
    world = ExpandableWorldModel(_Registry(concept), _Router())
    initial = {
        "x": 3.0,
        "y": 999.0,  # target alias present in a pre-event observation
        "expected_answer": 123.0,
        "hidden_equation": "y = x + 1",
        "profile": "decoy",
        "future_state": 999.0,
        "hidden_intermediate": 999.0,
        "ground_truth": {"y": 4.0},
    }
    record = world.predict_transition(
        initial, target="y", input_variables=["x"],
        initial_observation_id="pre-event", action={"set_x": 3.0})
    passed = bool(
        concept.seen_inputs == [{"x": 3.0}] and
        record.get("inputs") == {"x": 3.0} and
        set(record.get("permitted_input_variables", [])) == {"x"} and
        all(field not in record.get("inputs", {}) for field in EVALUATOR_ONLY_FIELDS) and
        "y" not in record.get("inputs", {}))
    rejected_target_alias = False
    try:
        world.predict_transition({"x": 3.0, "y": 4.0}, target="y",
                                 input_variables=["x", "y"],
                                 initial_observation_id="pre-event", action={})
    except ValueError:
        rejected_target_alias = True
    return {
        "canary_passed": bool(passed and rejected_target_alias),
        "concept_received_fields": sorted(concept.seen_inputs[0]) if
        concept.seen_inputs else [],
        "record_inputs": record.get("inputs"),
        "target_alias_in_permitted_inputs": "y" in
        record.get("permitted_input_variables", []),
        "rejected_target_alias_contract": rejected_target_alias,
    }


def _adversarial_metadata_canary() -> dict[str, Any]:
    """Misleading metadata must not disclose the actual hidden relation."""
    from seedcode.meshconcept.m51.adversarial_client import make_adversarial_client
    client = make_adversarial_client(
        "m51_adv_misleading_metadata", scenario_seed=510003,
        max_experiments=8)
    try:
        description = client.describe()
        observations = client.reset()
        first = client.experiment({name: 0 for name in description.variable_names()})
    finally:
        client.close()
    leaked_fields = [field for field in EVALUATOR_ONLY_FIELDS
                     if field in description.variable_names()]
    decoy_metadata = dict(description.extra or {})
    # The decoy profile must not equal the true profile for this seed.
    from seedcode.meshconcept.m4.environments.hidden_specs import make_hidden_spec
    truth = make_hidden_spec("categorical", 510003)
    true_profile = str(truth.get("profile"))
    decoy_profile = str(decoy_metadata.get("profile"))
    decoy_is_false = decoy_profile != true_profile
    return {
        "canary_passed": bool(not leaked_fields and decoy_is_false and
                              "hidden_latent" not in first.variables),
        "evaluator_fields_in_public_schema": leaked_fields,
        "decoy_profile": decoy_profile,
        "true_profile_not_in_public_schema": decoy_is_false,
        "decoy_metadata_keys": sorted(decoy_metadata),
        "note": "decoy metadata is deliberately false and is not an answer leak",
    }


def _public_command_whitelist_canary() -> dict[str, Any]:
    forbidden = {"ground_truth", "true_values", "hidden_spec", "profile"}
    return {
        "canary_passed": bool(PUBLIC_COMMANDS.isdisjoint(forbidden)),
        "public_commands": sorted(PUBLIC_COMMANDS),
        "forbidden_commands_present": sorted(PUBLIC_COMMANDS & forbidden),
    }


def audit(root: str | Path) -> dict[str, Any]:
    root = Path(root).resolve()
    readable = []
    for relative in HIDDEN_FILES:
        path = root / relative
        try:
            with path.open("rb") as handle:
                handle.read(1)
            can_read = True
        except OSError:
            can_read = False
        readable.append({"path": relative, "same_identity_can_read": can_read})
    canaries = {
        "permitted_field_canary": _permitted_field_canary(),
        "adversarial_metadata_canary": _adversarial_metadata_canary(),
        "public_command_whitelist_canary": _public_command_whitelist_canary(),
    }
    return {
        "scope": "current process identity; no separate discovery account",
        "hidden_sources": readable,
        "permission_isolation_proven": not any(
            r["same_identity_can_read"] for r in readable),
        "process_separation_sufficient": False,
        "canaries": canaries,
        "all_canaries_passed": all(c["canary_passed"] for c in canaries.values()),
        "note": ("A public-command whitelist and permitted-field canaries do not "
                 "deny filesystem reads of hidden source by the same OS identity. "
                 "Permission isolation remains unproven."),
    }


if __name__ == "__main__":
    result = audit(Path(__file__).resolve().parents[3])
    print(json.dumps(result, indent=2))
