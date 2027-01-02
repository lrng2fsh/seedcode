# M5.2 progress

## Completed before formal run

- Branch `research/meshconcept-m52-validation` started from `research/meshconcept-m51-audit`
  at `5a25837`; M2.1–M5/M5.1 artifacts preserved.
- Rewrote strict independent evaluator (Gates A–K) to derive all outcomes from validated
  unique raw records, real artifact/checkpoint hashes, raw committed predictions,
  execution logs and measured resources; rejects `None == None`, self-reported booleans,
  duplicate/replayed records, invalid/boolean/NaN/negative resources, unit/timing
  violations and target/evaluator-field leakage.
- Rewrote mutation harness: base synthetic fixture passes all gates; 66/66 negative
  mutations rejected covering all 28 mandatory requirements.
- Implemented and verified genuine OS/filesystem isolation on Windows: SAFER restricted
  token (`runas /trustlevel:0x20000`) plus ACL-protected evaluator directories; all seven
  protected categories denied to learner, evaluator parent read/hash verified, public
  read/write and permitted-field canary pass; leaky canary fails.
- Implemented 11 matched baselines with public-view-only fitting, cold/warm measurement,
  CUDA synchronisation, full resource schema/units/justifications and paired information
  access/budget ids.
- Expanded benchmark families A–G, including noise/confounding/changing/unidentifiable
  controls, empirical Family C out-of-language verification, MiniWorld changing
  conditions/perturbations, Family E composition components in the M4 grammar and Family
  F continual sequences.
- Implemented autonomous acquisition and downstream reuse with negative abstention
  controls and measured timings; pilot/smoke showed acquisition on identifiable tasks and
  abstention on controls.
- Implemented 8-arm knowledge transfer with strict normalization compatibility and
  source checkpoint preservation; mixed/negative results are preserved.
- Implemented continual learning 10/25/50/100 scaling, retention over all prior concepts
  and replay/modular comparisons; smoke size 25 passes strict Gate F.
- Implemented composition/abstraction with 6 architectures, unseen orderings, role
  permutation, depths 1–20 and public-output distillation; smoke passes strict Gate G.
- Implemented separate-process external MiniWorld verification with learned transition
  model weights hashed in artifacts, committed predictions, hashed plan execution logs
  and five negative controls; smoke passes strict Gate I.
- Implemented independent promotion false-positive/false-rejection evaluation with real
  contradiction-triggered M5 registry quarantine/rollback log; smoke passes strict Gate J.
- Implemented fresh-seed historical reproductions for M2.3, M4 and M5 plus M3 contract
  audit; smoke classifications derive by evaluator and pass strict Gate K.
- Added resource/budget accounting, report generation, freeze/confirmation manifests,
  standalone reviewer scorer (`scripts/m52_independent_score.py`), tests and docs.
- Fixed smoke finding: Gate A mutation fixture lacked Gate C negative controls and shared
  access/budget scenario keys; mutation harness now 66/66 rejected and base fixture passes
  all gates (verified before formal freeze).

## Formal v1 run and defect fix

- Freeze v1 (`freeze_manifest.json`, SHA-256 `eb15d866…`) and fresh confirmation seeds
  (`confirmation_seed_manifest.json`, SHA-256 `645d44b3…`) were generated and the formal
  CUDA run completed all stages A–J plus post-freeze confirmation (2254 ledger entries
  each, integrity manifests valid; wall ~1.35 h, CUDA-synchronised elapsed ~1.35 h,
  within 8 GPU-hours / 24 wall hours).
- Formal v1 was preserved as a failed infrastructure run under
  `docs/evidence/meshconcept-m52/failed_runs/formal_v1/` and
  `outputs/meshconcept/m52_formal_v1_failed/`. Its strict evaluator reported 21
  development and 19 confirmation record-integrity failures: `mesh_no_memory` warm runs
  intentionally re-acquire (no cache) and overwrote the cold-run artifact directory,
  invalidating previously hashed cold artifacts. Because integrity failed, all strict
  gates failed closed (`BLOCKED`); this is not treated as scientific evidence.
- Fixed the defect in `baseline_registry.py` by giving `mesh_no_memory` warm
  re-acquisitions a separate artifact directory so cold artifact hashes remain valid.
  Added a regression test covering cold+warm `mesh_no_memory` records. Thresholds,
  benchmarks, learner algorithms and evaluator criteria were not changed. V1 confirmation
  seeds are forbidden for v2.

## Formal v2 run and final decision

- Committed defect fix (`bc43e04`), froze v2 (`freeze_manifest_v2.json`, SHA-256
  `c95bc9f7…`), generated fresh v2 confirmation seeds (`confirmation_seed_manifest_v2.json`,
  SHA-256 `c2df5985…`) in a separate process excluding dev and v1 seeds.
- Formal CUDA run completed all stages A–J plus post-freeze confirmation: exit 0, zero
  record integrity issues, ledgers valid (2254 dev / 2252 confirmation entries), integrity
  manifests valid, freeze verification valid. Wall/CUDA-synchronised elapsed ~1.36 h for
  v2 (~2.72 h total including preserved v1, within 8 GPU-hours / 24 wall hours).
- Strict evaluator gates in **both** development and untouched confirmation:
  A/B/D/F/G/H/I/J/K PASS; **C FAIL**; **E FAIL**. Final decision: **REVISE**.
- Gate C failure: `A_threshold` missed on 2/5 dev and 3/5 confirmation seeds, downstream
  reuse 0.90/0.887, and one dev `D_unidentifiable` control falsely acquired by a neural
  candidate. Gate E failure: complete valid 11-baseline matrix, but `mesh_full` cold
  median ~3.04s vs ~0.196s for `symbolic_cached` (~15.5× slower) despite 0.975–1.0 vs
  0.292 accuracy. Both failures are preserved as scientific negative results.
- Standalone reviewer scorer (`scripts/m52_independent_score.py`) recomputed all gate
  statuses identically and returned REVISE for both dev and confirmation raw evidence.
- Archived complete evidence, reviewer package, mutation coverage matrix, isolation
  logs/probe artifact, raw evidence, resource matrix, per-seed/family statistics,
  historical reproduction, failed/negative results and v1 failure under
  `docs/evidence/meshconcept-m52/`.

## Outstanding (reasons for REVISE)

- Fix threshold acquisition/abstention reliability and eliminate false acquisition on
  unidentifiable controls.
- Address cold-acquisition efficiency: neural search candidates dominate cost relative to
  symbolic caching; warm reuse and memory ablations do not offset ~15.5× cold cost.
- Broaden transfer/composition generality and eliminate collision-task internal/external
  planning mismatch; M3 remains only QUALIFIED.
- M6 is not justified under the pre-registered decision rule; a new frozen protocol and
  independent confirmation would be required after targeted revisions.
