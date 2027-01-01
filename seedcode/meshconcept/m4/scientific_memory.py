"""Persistent scientific memory with hypothesis lifecycles and resumable investigations."""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

from seedcode.meshconcept.m21.common import atomic_write_json, read_json
from seedcode.meshconcept.m4.hypotheses import Hypothesis
from seedcode.meshconcept.m4.observation import Observation

LIFECYCLE_STATES = (
    "PROPOSED", "UNDER_INVESTIGATION", "REJECTED", "INCONCLUSIVE", "REVISED",
    "VALIDATED",
)
ALLOWED_TRANSITIONS: dict[str, set[str]] = {
    "PROPOSED": {"UNDER_INVESTIGATION", "REJECTED", "INCONCLUSIVE", "VALIDATED",
                 "REVISED"},
    "UNDER_INVESTIGATION": {"REJECTED", "INCONCLUSIVE", "REVISED", "VALIDATED"},
    "REJECTED": {"PROPOSED", "REVISED"},
    "INCONCLUSIVE": {"PROPOSED", "UNDER_INVESTIGATION", "REVISED", "VALIDATED",
                     "REJECTED"},
    "REVISED": {"PROPOSED", "UNDER_INVESTIGATION", "REVISED", "VALIDATED", "REJECTED"},
    "VALIDATED": {"REVISED", "REJECTED", "INCONCLUSIVE"},
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class MemoryError(ValueError):
    """Raised for invalid scientific-memory operations."""


class ScientificMemory:
    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path is not None else None
        self.entries: dict[str, dict[str, Any]] = {}
        self.experimental_records: list[dict[str, Any]] = []
        self.checkpoints: dict[str, dict[str, Any]] = {}
        self._sequence = 0
        self._record_sequence = 0
        if self.path is not None and self.path.exists():
            self.load()

    # ---- persistence ---------------------------------------------------
    def save(self, path: str | Path | None = None) -> None:
        target = Path(path) if path is not None else self.path
        if target is None:
            return
        atomic_write_json(target, {
            "schema_version": "meshconcept-m4-scientific-memory-v1",
            "sequence": self._sequence,
            "record_sequence": self._record_sequence,
            "entries": self.entries,
            "experimental_records": self.experimental_records,
            "checkpoints": self.checkpoints,
        })

    def load(self, path: str | Path | None = None) -> None:
        target = Path(path) if path is not None else self.path
        if target is None:
            return
        if not target.exists():
            return
        data = read_json(target)
        if data.get("schema_version") != "meshconcept-m4-scientific-memory-v1":
            raise MemoryError("unsupported scientific-memory schema")
        self.entries = {str(k): dict(v) for k, v in (data.get("entries") or {}).items()}
        self.experimental_records = [dict(v) for v in
                                     (data.get("experimental_records") or [])]
        self.checkpoints = {str(k): dict(v) for k, v in
                            (data.get("checkpoints") or {}).items()}
        self._sequence = int(data.get("sequence", len(self.entries)))
        self._record_sequence = int(data.get("record_sequence",
                                             len(self.experimental_records)))

    # ---- entries and lifecycle ----------------------------------------
    def _next_id(self) -> str:
        self._sequence += 1
        return f"m4mem{self._sequence:05d}"

    def _find_by_fingerprint(self, hypothesis: Hypothesis) -> dict[str, Any] | None:
        fp = hypothesis.fingerprint()
        for entry in self.entries.values():
            if entry.get("spec_fingerprint") == fp:
                return entry
        return None

    def propose(self, hypothesis: Hypothesis, *, environment: str = "",
                provenance: str = "investigator", evidence_ids: Iterable[str] = (),
                status: str = "PROPOSED", tags: Iterable[str] = (),
                force_new: bool = False) -> dict[str, Any]:
        if status not in LIFECYCLE_STATES:
            raise MemoryError(f"invalid lifecycle status: {status}")
        existing = None if force_new else self._find_by_fingerprint(hypothesis)
        if existing is not None and existing["status"] != "REJECTED":
            return existing
        entry_id = self._next_id()
        now = _utc_now()
        entry = {
            "entry_id": entry_id,
            "status": status,
            "environment": str(environment),
            "hypothesis_id": hypothesis.hypothesis_id,
            "spec_fingerprint": hypothesis.fingerprint(),
            "spec": hypothesis.canonical_spec(),
            "description": hypothesis.description,
            "complexity": int(hypothesis.complexity or 0),
            "provenance": str(provenance),
            "tags": [str(t) for t in tags],
            "evidence_ids": [str(e) for e in evidence_ids],
            "contradictions": [],
            "history": [{"at": now, "status": status, "reason": "proposed"}],
            "created_at_utc": now,
            "updated_at_utc": now,
            "sequence": int(entry_id.replace("m4mem", "")) if entry_id.startswith(
                "m4mem") else 0,
        }
        self.entries[entry_id] = entry
        self.save()
        return entry

    def get(self, entry_id: str) -> dict[str, Any]:
        if entry_id not in self.entries:
            raise KeyError(entry_id)
        return self.entries[entry_id]

    def hypothesis(self, entry_id: str) -> Hypothesis:
        return Hypothesis.from_dict({
            "spec": self.entries[entry_id]["spec"],
            "complexity": self.entries[entry_id].get("complexity"),
            "description": self.entries[entry_id].get("description"),
        })

    def set_status(self, entry_id: str, status: str, *, reason: str = "",
                   evidence_ids: Iterable[str] = (),
                   contradiction: Mapping[str, Any] | None = None) -> dict[str, Any]:
        if status not in LIFECYCLE_STATES:
            raise MemoryError(f"invalid lifecycle status: {status}")
        entry = self.get(entry_id)
        old = entry["status"]
        if status != old and status not in ALLOWED_TRANSITIONS.get(old, set()):
            raise MemoryError(f"invalid lifecycle transition {old} -> {status}")
        now = _utc_now()
        entry["status"] = status
        entry["updated_at_utc"] = now
        ids = [str(e) for e in evidence_ids]
        for eid in ids:
            if eid not in entry["evidence_ids"]:
                entry["evidence_ids"].append(eid)
        if contradiction is not None:
            payload = {"at": now, "old_status": old, "new_status": status,
                       "reason": str(reason), **dict(contradiction)}
            entry["contradictions"].append(payload)
        entry["history"].append({
            "at": now, "from": old, "status": status, "reason": str(reason),
            "evidence_ids": ids,
        })
        self.save()
        return entry

    def mark_under_investigation(self, entry_id: str, *, reason: str = "",
                                 evidence_ids: Iterable[str] = ()):
        return self.set_status(entry_id, "UNDER_INVESTIGATION", reason=reason,
                               evidence_ids=evidence_ids)

    def reject(self, entry_id: str, *, reason: str = "", evidence_ids: Iterable[str] = (),
               contradiction: Mapping[str, Any] | None = None):
        payload = dict(contradiction or {})
        payload.setdefault("kind", "hypothesis_rejected")
        return self.set_status(entry_id, "REJECTED", reason=reason,
                               evidence_ids=evidence_ids, contradiction=payload)

    def mark_inconclusive(self, entry_id: str, *, reason: str = "",
                          evidence_ids: Iterable[str] = ()):
        return self.set_status(entry_id, "INCONCLUSIVE", reason=reason,
                               evidence_ids=evidence_ids)

    def revise(self, old_entry_id: str, new_hypothesis: Hypothesis, *,
               reason: str = "", evidence_ids: Iterable[str] = (),
               mark_old: bool = True) -> dict[str, Any]:
        if mark_old:
            self.set_status(old_entry_id, "REVISED", reason=reason,
                            evidence_ids=evidence_ids,
                            contradiction={"kind": "superseded_by_new_hypothesis",
                                           "new_spec_fingerprint":
                                               new_hypothesis.fingerprint()})
        return self.propose(new_hypothesis, environment=self.get(old_entry_id).get(
            "environment", ""), provenance="revised", evidence_ids=evidence_ids,
            status="PROPOSED", force_new=True, tags=["revised"])

    def validate(self, entry_id: str, *, reason: str = "",
                 evidence_ids: Iterable[str] = (), validation_score: float | None = None):
        entry = self.set_status(entry_id, "VALIDATED", reason=reason,
                                evidence_ids=evidence_ids)
        if validation_score is not None:
            entry["validation_score"] = float(validation_score)
            self.save()
        return entry

    def apply_new_evidence(self, entry_id: str, *, validation_passed: bool,
                           evidence_ids: Iterable[str] = (), reason: str = "",
                           contradiction: Mapping[str, Any] | None = None
                           ) -> dict[str, Any]:
        """Override stale validated memory when new external evidence contradicts it."""
        entry = self.get(entry_id)
        if validation_passed:
            if entry["status"] in ("PROPOSED", "UNDER_INVESTIGATION", "INCONCLUSIVE",
                                   "REVISED"):
                return self.validate(entry_id, reason=reason, evidence_ids=evidence_ids)
            return entry
        if entry["status"] == "VALIDATED":
            payload = dict(contradiction or {})
            payload.setdefault("kind", "new_external_evidence_contradiction")
            return self.set_status(entry_id, "REVISED", reason=reason or
                                   "stale validated memory overridden by new evidence",
                                   evidence_ids=evidence_ids, contradiction=payload)
        if entry["status"] in ("PROPOSED", "UNDER_INVESTIGATION"):
            return self.reject(entry_id, reason=reason, evidence_ids=evidence_ids,
                               contradiction=contradiction)
        return entry

    def list_entries(self, *, status: str | None = None, environment: str | None = None
                     ) -> list[dict[str, Any]]:
        result = []
        for entry in self.entries.values():
            if status is not None and entry.get("status") != status:
                continue
            if environment is not None and entry.get("environment") != environment:
                continue
            result.append(entry)
        return result

    def retrieve_hypotheses(self, *, environment: str | None = None,
                            statuses: Iterable[str] = ("VALIDATED", "REVISED"),
                            target: str | None = None) -> list[tuple[dict[str, Any], Hypothesis]]:
        allowed = set(statuses)
        result: list[tuple[dict[str, Any], Hypothesis]] = []
        for entry in self.entries.values():
            if entry.get("status") not in allowed:
                continue
            if environment is not None and entry.get("environment") != environment:
                continue
            hyp = self.hypothesis(entry["entry_id"])
            if target is not None and hyp.output != target:
                continue
            result.append((entry, hyp))
        result.sort(key=lambda pair: (0 if pair[0].get("status") == "VALIDATED" else 1,
                                      -float(pair[0].get("sequence", 0))))
        return result

    # ---- prior external experimental records (knowledge reuse) --------
    def record_experiment_observations(self, observations: Iterable[Observation], *,
                                       environment: str, tag: str = "prior_experiment",
                                       variable_names: Iterable[str] | None = None
                                       ) -> int:
        added = 0
        for obs in observations:
            if obs.source != "external":
                raise MemoryError("only external observations may be stored as prior "
                                  "experimental memory")
            self._record_sequence += 1
            self.experimental_records.append({
                "record_id": f"m4rec{self._record_sequence:06d}",
                "environment": str(environment), "tag": str(tag),
                "variables": [str(v) for v in (variable_names or obs.variables.keys())],
                "observation": obs.to_dict(),
                "provenance": "external_prior_environment",
            })
            added += 1
        self.save()
        return added

    def retrieve_prior_observations(self, *, environment: str,
                                    variable_names: Iterable[str] | None = None,
                                    limit: int | None = None) -> list[Observation]:
        wanted = set(str(v) for v in variable_names) if variable_names is not None else None
        result: list[Observation] = []
        for record in reversed(self.experimental_records):
            if record.get("environment") != environment:
                continue
            obs = Observation.from_dict(record["observation"])
            if obs.source != "external":
                continue
            if wanted is not None and not wanted.issubset(obs.variables.keys()):
                continue
            result.append(obs)
            if limit is not None and len(result) >= int(limit):
                break
        result.reverse()
        return result

    # ---- resumable investigation checkpoints ---------------------------
    def save_checkpoint(self, investigation_id: str, state: Mapping[str, Any]) -> None:
        payload = copy.deepcopy(dict(state))
        payload["saved_at_utc"] = _utc_now()
        self.checkpoints[str(investigation_id)] = payload
        self.save()

    def load_checkpoint(self, investigation_id: str) -> dict[str, Any] | None:
        item = self.checkpoints.get(str(investigation_id))
        return copy.deepcopy(item) if item is not None else None

    def clear_checkpoint(self, investigation_id: str) -> None:
        self.checkpoints.pop(str(investigation_id), None)
        self.save()

    # ---- summaries -----------------------------------------------------
    def summary(self) -> dict[str, Any]:
        counts: dict[str, int] = {}
        for entry in self.entries.values():
            counts[entry["status"]] = counts.get(entry["status"], 0) + 1
        return {
            "total_entries": len(self.entries),
            "status_counts": counts,
            "rejected_retained": int(counts.get("REJECTED", 0)),
            "contradictions_recorded": int(sum(len(e.get("contradictions", []))
                                               for e in self.entries.values())),
            "prior_experimental_records": len(self.experimental_records),
            "checkpoints": len(self.checkpoints),
            "lifecycle_states": list(LIFECYCLE_STATES),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "meshconcept-m4-scientific-memory-v1",
            "sequence": self._sequence, "record_sequence": self._record_sequence,
            "entries": copy.deepcopy(self.entries),
            "experimental_records": copy.deepcopy(self.experimental_records),
            "checkpoints": copy.deepcopy(self.checkpoints),
        }
