# M4 Scientific Memory and Resumable Investigations

## Persistent format

`seedcode/meshconcept/m4/scientific_memory.py` stores an atomic JSON document
(`memory/scientific_memory.json`) with:
- entries keyed by `m4memNNNNN`: status, environment, spec fingerprint, executable spec,
  description, complexity, provenance, tags, evidence IDs, contradictions, full history,
  timestamps;
- prior experimental records: external observations stored separately with provenance
  `external_prior_environment` (non-external observations are rejected);
- investigation checkpoints keyed by investigation id (action history, external evidence
  store, accepted relations, completed targets, screening state, accounting).

## Hypothesis lifecycle

Supported statuses:

| Status | Meaning |
|---|---|
| `PROPOSED` | Hypothesis suggested from prior knowledge or a candidate generator |
| `UNDER_INVESTIGATION` | Actively being evaluated against external evidence |
| `REJECTED` | Refuted by external prediction mismatch or failed validation; retained |
| `INCONCLUSIVE` | Insufficient/budget-limited/unidentifiable evidence; no acceptance |
| `REVISED` | Previously accepted/validated hypothesis contradicted by newer external evidence or superseded |
| `VALIDATED` | Passed independent fresh-environment validation |

Transition table is explicit (`ALLOWED_TRANSITIONS`); invalid transitions raise.
Rejected entries are never deleted; contradictions and history remain attached.
`apply_new_evidence` overrides a stale `VALIDATED` entry to `REVISED` with a recorded
contradiction when new external evidence fails prediction. `revise` creates a new entry
from the corrected hypothesis and marks the old one revised.

## Resumable investigation protocol

- After endogenous screening and after each completed target, the investigator writes a
  checkpoint into the supplied `ScientificMemory` checkpoint store.
- Completed targets and evidence are serialized; main-environment action history is
  stored with its observations.
- On resume, a fresh isolated worker process is started with the same public scenario
  seed; the stored main action history is deterministically replayed (verifying stored
  observations), the evidence store/relations/completed targets are restored, and the
  investigation continues from the next target without re-counting replay actions as
  new experiments.
- The Stage F benchmark runs a categorical composition target with `stop_after_targets=1`
  (status `IN_PROGRESS`), resumes from the persistent checkpoint, and compares the final
  validated relations to an uninterrupted run.

## Stage F evidence

`validation_memory.json` records:
- memory lifecycle confirmation that all six lifecycle states appear in history,
  rejected entry retained with contradiction, stale validated entry revised with
  contradiction, revision validated, persistent reload retains entries and prior
  external observations;
- resume checks: checkpoint created/persisted, partial stop, resumed completion, exact
  match to uninterrupted relation set, no duplicate evidence observation IDs;
- independent wrong-prediction rejection results;
- false-validation/abstention benchmark cases.
