# MeshConcept Phase 1 — progress, formal results and handoff

Status: **Phase 1 implementation and formal benchmark complete (M0–M2 + basic retention).**
Formal result: **pre-registered accuracy criteria failed → recommendation `stop`** (do not start
M3–M7; preserve evidence and review before any revision). A negative result was an acceptable
outcome and is reported without changing thresholds or introducing extra complexity.

- Branch: `research/meshconcept` (not merged into `main`)
- Implementation commit used by the formal run: `f678d1ebd7d0517527ed68122993a5501580eaad`
  (`environment.json` recorded `git_dirty: false`)
- Frozen protocol: `configs/meshconcept/protocol_v1.json`,
  SHA-256 `e17b629b34f998a676db0dbce7b4c6ce80611b4404e148733d81043a326977c2`
- Full run workspace (gitignored): `outputs/meshconcept/v01/`
- Compact committed evidence: [`docs/evidence/meshconcept-v01/`](../evidence/meshconcept-v01/)

## Environment and commands

- Hardware/software: Windows, `.venv`, Python 3.12.0, PyTorch 2.7.1+cu118,
  NVIDIA GeForce GTX 1060 6 GB, NumPy, safetensors, psutil.
- Formal benchmark command (run from repository root):

```powershell
.venv\Scripts\seedcode.exe mesh benchmark --device cuda --seeds 42 43 44 45 46 --steps 1000 --output outputs/meshconcept/v01 --overwrite
```

- Run outcome: `formal_protocol_run: true`; protocol fingerprints verified; all primitive and
  suite targets independently verified by the symbolic baseline (100%); wall time
  `2019.5 s` (~33.7 min); peak CPU RSS `1920.3 MB`; peak CUDA allocated `20.6 MB`
  (reserved `26.0 MB`).
- Test evidence on final code:
  - `python -m pytest tests/meshconcept -q` → **36 passed** (includes the CUDA smoke test on
    this GTX 1060; the test skips explicitly when CUDA is unavailable).
  - `python -m pytest tests -q` → **304 passed in 163.99 s** (36 new + 268 pre-existing
    SeedCode regression tests).
- CPU smoke benchmark: `seedcode mesh benchmark --config configs/meshconcept/smoke.json
  --device cpu --output outputs/meshconcept/smoke --overwrite` completed in ~19 s and produced
  all required artifacts labelled `formal_protocol_run: false` / `not_a_formal_run`.
- CUDA-unavailable error path is tested: `--device cuda` with CUDA masked exits with code 2 and
  `CUDA requested but unavailable`, creates no output directory and does not fall back to CPU.

## Implemented scope

- M0: 10 independent micro-models (`add, sub, mul, div, min, max, gt, lt, abs, neg`), reference
  8→16→16→8 ReLU MLP with 552 trainable parameters, each with own optimizer/weights/checkpoint.
  Split results, interpolation (in-domain test) and extrapolation reported separately.
- Standard protocol: `ConceptMessage` with validated rank-1 tensor payload, explicit
  `mesh.vector8.scalar.v1` schema, optional/uncalibrated confidence, trace ids; schema checked
  before message payloads become consumer inputs; no normalization (identity rule).
- Registry/persistence: in-memory index + JSON store behind a `RegistryStore` interface;
  discovery by capability/contract/arity; load/unload, active/inactive tracking, total/active
  parameter counts; version bump on replacement; self-hashing safetensors/torch checkpoints
  with manifest/tensor verification and atomic writes.
- Mesh execution: DAG validation (cycles, unknown/duplicate refs, dead nodes, arity/schema/
  capability mismatch, retired/unknown models), limits (nodes, inputs, depth, activated models,
  outputs), deterministic dependency order, branching/merging, lazy activation of only relevant
  models, intermediate outputs, activated model ids/counts, latency, ConceptMessage records.
- M1 deterministic graphs: Add→Multiply, Subtract→Absolute, Multiply→Greater-than and full
  diamond; traces for every seed in `outputs/meshconcept/v01/execution_traces/` (also copied
  under `docs/evidence/meshconcept-v01/execution_traces/`).
- M2 suites: observed combos, unseen combos, unseen structures, depth 2/3/4, composition
  extrapolation, retention-combined, M1 suites; generated deterministically and fingerprinted.
  Dense baselines receive composition fine-tuning only on the four depth-2 training templates;
  test structures/combos are excluded and MeshConcept units receive no composition training.
- Baselines: A monolithic op-conditioned MLP (5,588 params), B MeshConcept (5,520 total / 552
  active per call), C symbolic exact arithmetic (reference only), D shared-trunk MoE (5,496
  total / 924 active per call); plus no-composition and matched-examples controls.
- Retention: five old capabilities, then five new capabilities; old checkpoint hashes and
  isolated performance verified; combined old+new suite evaluated; compared with monolithic
  sequential, replay, and 5x matched-example variants.
- CLI: `seedcode mesh init|train|evaluate|benchmark|inspect|report`, integrated into the
  existing SeedCode CLI. MeshConcept imports no transformer/evolution/RSI/research/neural-graph
  modules; only `seedcode.core.runtime` (`get_device`, `set_seed`) is reused, with
  `seedcode.training.trainer` re-exporting the same helpers unchanged.

## Formal results (5 seeds, mean ± sample std; exact full tables in `report.md`)

### M0 — primitives

| Arm | Add/Sub in-domain exact | All primitives exact | Primitive MAE | Test MSE | Primitive extrapolation exact | Generalization gap |
|---|---:|---:|---:|---:|---:|---:|
| **mesh** | **0.9730 ± 0.0290** | **0.8210 ± 0.0103** | **0.8025 ± 0.0440** | **5.835 ± 0.468** | **0.5270 ± 0.0360** | 0.2940 ± 0.0324 |
| monolithic (A) | 0.1027 ± 0.0237 | 0.1032 ± 0.0322 | 3.5065 ± 0.2000 | 32.214 ± 1.734 | 0.0237 ± 0.0079 | 0.0795 ± 0.0334 |
| monolithic_no_composition | 0.1486 ± 0.0272 | 0.1966 ± 0.0151 | 2.8410 ± 0.1199 | 31.413 ± 3.635 | 0.0314 ± 0.0219 | 0.1651 ± 0.0225 |
| modular (D) | 0.2631 ± 0.0378 | 0.4590 ± 0.0495 | 1.7918 ± 0.0676 | 14.736 ± 0.155 | 0.2249 ± 0.0280 | 0.2341 ± 0.0408 |
| modular_no_composition | 0.7604 ± 0.0863 | 0.7313 ± 0.0246 | 0.9467 ± 0.0304 | 6.344 ± 0.457 | 0.4009 ± 0.0463 | 0.3304 ± 0.0520 |
| monolithic_matched_examples | 0.5351 ± 0.1708 | 0.3143 ± 0.0553 | 1.3731 ± 0.3345 | 4.775 ± 2.901 | 0.0840 ± 0.0165 | 0.2302 ± 0.0490 |
| modular_matched_examples | 0.5784 ± 0.1007 | 0.5496 ± 0.0723 | 1.1022 ± 0.3323 | 6.198 ± 4.120 | 0.3582 ± 0.0284 | 0.1915 ± 0.0595 |

Mesh per-operation in-domain exact-match: `lt 0.9982`, `gt 0.9766`, `sub 0.9766`, `add 0.9694`,
`min 0.9676`, `max 0.9333`, `neg 0.9200`, `abs 0.7200`, `div 0.6857`, **`mul 0.0631`**.
Primitive add/sub threshold (≥ 0.99) failed: mean 0.9730; seed 42 = 1.0000, seed 45 = 0.9955,
but seeds 43/44/46 = 0.9279 / 0.9640 / 0.9775. Seed-42 add retrain state hash matched the saved
checkpoint (`true`), i.e., training is deterministic; reproducibility criterion still failed
because not all seeds met the accuracy thresholds.

### M1 — deterministic communication graphs (mean exact-match)

| Arm | Add→Mul | Sub→Abs | Mul→Gt | Full diamond | Primitive latency (ms/sample, batched estimate) |
|---|---:|---:|---:|---:|---:|
| mesh | 0.0500 | 0.5560 | 0.5820 | 0.0327 | 0.00268 ± 0.00020 |
| monolithic | 0.0260 | 0.1000 | 0.0390 | 0.0207 | 0.00352 ± 0.00013 |
| modular | 0.0170 | 0.3900 | 0.3250 | 0.0200 | 0.01888 ± 0.00109 |
| monolithic_matched_examples | 0.1640 | 0.0870 | 0.1110 | 0.1513 | 0.00344 ± 0.00009 |
| modular_matched_examples | 0.0780 | 0.1670 | 0.6160 | 0.1053 | 0.01901 ± 0.00183 |

Mesh communication accuracy averaged 0.3052; the diamond result (0.0327) is degraded by the
poorly learned multiplication primitive. Activated model counts and per-node intermediate
errors/latencies are in the traces and `metrics.json`.

### M2 — compositional generalization

| Arm | Observed combos | Unseen combos | Unseen structures | Held-out composition mean | Composition extrapolation | Gen. gap (observed − unseen structure) |
|---|---:|---:|---:|---:|---:|---:|
| **mesh** | 0.4060 ± 0.0409 | 0.5540 ± 0.0280 | 0.2067 ± 0.0293 | **0.3889 ± 0.0205** | 0.0573 ± 0.0202 | 0.1993 ± 0.0301 |
| monolithic (A) | 0.0520 ± 0.0102 | 0.0413 ± 0.0126 | 0.0333 ± 0.0118 | 0.0422 ± 0.0041 | 0.0060 ± 0.0028 | 0.0187 ± 0.0174 |
| monolithic_no_composition | 0.0440 ± 0.0080 | 0.0980 ± 0.0222 | 0.0500 ± 0.0153 | 0.0640 ± 0.0080 | 0.0040 ± 0.0037 | −0.0060 ± 0.0213 |
| modular (D) | 0.2647 ± 0.0368 | 0.4187 ± 0.0345 | 0.1140 ± 0.0213 | 0.2658 ± 0.0183 | 0.0460 ± 0.0182 | 0.1507 ± 0.0390 |
| modular_no_composition | 0.2647 ± 0.0395 | 0.4893 ± 0.0292 | 0.1360 ± 0.0095 | 0.2967 ± 0.0204 | 0.0347 ± 0.0084 | 0.1287 ± 0.0363 |
| monolithic_matched_examples | 0.3860 ± 0.0421 | 0.1787 ± 0.0473 | 0.0720 ± 0.0183 | 0.2122 ± 0.0269 | 0.0227 ± 0.0092 | 0.3140 ± 0.0324 |
| modular_matched_examples | 0.3987 ± 0.0434 | 0.4833 ± 0.0232 | 0.2460 ± 0.0290 | 0.3760 ± 0.0205 | 0.0687 ± 0.0156 | 0.1527 ± 0.0465 |

Depth curve (mesh): depth 2 `0.3913`, depth 3 `0.3387`, depth 4 `0.1920`; mean unique activated
models per template `2.86`, mean model nodes `2.89`. Held-out composition threshold (≥ 0.95)
failed by a wide margin (0.3889). Mesh numerically outperformed every dense neural arm,
but the pre-registered **composition advantage** criterion (≥ +0.05 absolute vs the strongest
non-mesh neural baseline mean, paired by seed) was **not** met: mesh 0.3889 vs
`modular_matched_examples` 0.3760 → **+0.0129** (positive in 4/5 seeds = 0.80, but below 0.05).

### Retention (five old, then five new capabilities)

| Arm | Old before | Old after | Old retention | New acquisition | Combined suite | Frozen ckpts unchanged | New-stage train s | Total params |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| **mesh** | 0.7298 ± 0.0249 | 0.7298 ± 0.0249 | **1.0000 ± 0.0000** | **0.9123 ± 0.0110** | 0.4360 ± 0.0320 | yes (isolated unchanged: yes) | 12.38 ± 0.97 | 5,520 |
| monolithic_sequential | 0.2032 ± 0.0716 | 0.0670 ± 0.0313 | n/a (undefined: a before value is zero) | 0.3387 ± 0.0183 | 0.1773 ± 0.0390 | no | 2.64 ± 0.21 | 5,588 |
| monolithic_replay | 0.2032 ± 0.0716 | 0.3404 ± 0.0688 | n/a (undefined) | 0.2480 ± 0.0297 | 0.1240 ± 0.0235 | no | 3.02 ± 0.22 | 5,588 |
| monolithic_sequential_matched_examples | 0.7311 ± 0.0374 | 0.0605 ± 0.0373 | 0.0794 ± 0.0499 | 0.8235 ± 0.0182 | 0.2000 ± 0.0160 | no | 13.08 ± 0.84 | 5,588 |
| monolithic_replay_matched_examples | 0.7311 ± 0.0374 | 0.7715 ± 0.0718 | 1.0664 ± 0.0601 | 0.7363 ± 0.0385 | 0.4580 ± 0.0433 | no | 14.94 ± 0.78 | 5,588 |

- Mesh frozen-checkpoint hashes (manifest, tensor, weights file) were byte-identical before and
  after adding the five new micro-models; reloaded old models reproduced identical isolated
  predictions; routing/interface compatibility and discovery of old+new models passed.
- Combined system suite accuracy after adding new micro-models was **0.4360** (not inferred from
  frozen weights alone).
- Pre-registered **retention advantage** (vs strongest *sequential* monolithic baseline) was
  satisfied: mesh 1.0000 vs `monolithic_sequential_matched_examples` 0.0794 → +0.9206, positive
  in 5/5 seeds. **However**, the matched-example replay monolithic baseline retained old
  capabilities at 1.0664 and scored 0.4580 on the combined suite (slightly above mesh 0.4360),
  with lower new-capability acquisition (0.7363 vs mesh 0.9123). Retention is therefore **not**
  a unique advantage over replay; replay was reported separately per protocol and was not part
  of the pre-registered retention comparator.
- Active-parameter **structural** advantage satisfied: mesh 552 active per call vs monolithic
  5,588 → fraction 0.0988 ≤ 0.25; total budget difference 1.23% ≤ 10%. Modular baseline active
  per call is 924 (MeshConcept activates 59.7% of that).

### Pre-registered criteria and decision

| Criterion | Threshold | Observed | Satisfied |
|---|---|---|---:|
| Add/sub in-domain exact-match | ≥ 0.99 | 0.9730 ± 0.0290 | no |
| Held-out composition exact-match | ≥ 0.95 | 0.3889 ± 0.0205 | no |
| Frozen micro-model checkpoints | unchanged | all 5 seeds unchanged | yes |
| Isolated frozen-model performance | no degradation (≤ 0.0) | 0.0 all seeds | yes |
| Reproducible across five seeds | all seeds meet thresholds + seed-42 retrain hash | retrain hash true; thresholds not met on all seeds | no |
| Advantage: composition | ≥ +0.05, ≥ 80% seeds positive | +0.0129, 80% positive (vs modular_matched_examples) | no |
| Advantage: retention | ≥ +0.05, ≥ 80% seeds positive | +0.9206, 100% positive (vs sequential matched) | yes |
| Advantage: active parameters | ≤ 0.25 fraction, total diff ≤ 10% | 0.0988 fraction, 1.23% diff | yes |

**Decision: `stop`** — both primary accuracy thresholds failed. Per the pre-registered rule and
the research specification, this records an architecture-level failure of the Phase 1 success
criteria; M3–M7 were **not** started and must not be started automatically.

## Observed failures and interpretation

- **Multiplication is not learned reliably**: in-domain exact-match `mul = 0.0631`. Raw MSE
  regression on unnormalized targets up to 100 (and up to 400 in extrapolation) learns an
  approximate surface whose rounded exact-match is near chance at the 0.5 rounding boundary.
  This single primitive drives the poor diamond/`(a+b)*(c-d)` compositions and the low observed
  composition suite.
- **Add/sub threshold narrowly missed** (0.9730 vs 0.99), with seed-level variation (0.9279 to
  1.0000); 552-parameter MLPs trained for 1000 steps on 264 unique training pairs do not
  consistently resolve exact integers after rounding across the full `[-10, 10]` grid.
- **Division** (0.6857), **abs** (0.7200) and **neg** (0.9200) are also below the
  "exact arithmetic" level; comparison/max/min operations reach 0.93–0.998.
- **Composition error compounds**: held-out composition mean 0.3889, unseen structures 0.2067,
  depth curve 0.391 → 0.339 → 0.192, composition extrapolation 0.0573. Unseen-combination
  accuracy (0.5540) is higher than observed-combination accuracy (0.4060) because the observed
  templates rely more heavily on the poorly learned multiplication primitive and on `div`.
- **Extrapolation degrades**: primitive exact-match falls from 0.8210 in-domain to 0.5270
  outside the training range; the generalization gap is 0.2940.
- **Dense baselines also fail absolute accuracy**, and dense composition fine-tuning causes
  forgetting in the jointly trained nets: modular primitives fall from 0.7313
  (`modular_no_composition`) to 0.4590 (`modular`) and add/sub from 0.7604 to 0.2631; monolithic
  primitives fall from 0.1966 to 0.1032. MeshConcept's frozen units do not exhibit this
  forgetting, which is the measured basis of its retention result.
- **Relative vs absolute evidence**: MeshConcept clearly outperformed the mandatory monolithic
  Baseline A on composition (0.3889 vs 0.0422), retention (1.0 vs undefined/0.079) and active
  parameters. The matched-examples modular baseline D closed most of the composition gap
  (0.3760 vs 0.3889), and replay matched-example monolithic matched or slightly exceeded mesh
  on retention/combined system accuracy. The three pre-registered absolute accuracy criteria
  therefore remain unmet; the result does **not** support proceeding to later milestones.

## Limitations

- Tiny synthetic arithmetic and an explicit 8-vector interface; no claim about natural language,
  open-ended tasks, emergent intelligence, recursive self-improvement or any deferred milestone.
- Capabilities are manually assigned; oracle routing is deterministic (M3 not implemented).
- MeshConcept receives no composition training while dense baselines receive four-template
  composition fine-tuning; budgets are inherently mismatched across architectures and both
  primary (per-model steps) and 10x matched-example conditions are reported separately.
- Five seeds, single training budget (1000 steps), one architecture (552-param MLP), no
  hyperparameter tuning; any revision must be a new pre-registered study, not post-hoc threshold
  editing.
- Latency figures are batched per-sample estimates; peak memory is process/device-level.
- Full raw per-seed `metrics.json` lives in the gitignored `outputs/meshconcept/v01/`; committed
  evidence includes the compact summary and all tables needed to audit the decision.

## Reproduction

```powershell
.venv\Scripts\python.exe -m pytest tests/meshconcept -q
.venv\Scripts\python.exe -m pytest tests -q
.venv\Scripts\seedcode.exe mesh benchmark --device cuda --seeds 42 43 44 45 46 --steps 1000 --output outputs/meshconcept/v01 --overwrite
.venv\Scripts\seedcode.exe mesh report --workspace outputs/meshconcept/v01
.venv\Scripts\seedcode.exe mesh inspect --workspace outputs/meshconcept/v01 --seed 42
```

## Next action

Review the negative Phase 1 result and the evidence package before any revision. Options that
would require a **new** pre-registered protocol (not started, not implied by this work): improve
primitive learnability (representation/target scaling or more capacity/steps) while keeping the
same primitives-only independent-training design; compare against matched-examples modular and
replay monolithic baselines as primary comparators; or narrow the research question to the
retention/parameter-efficiency properties that were supported relative to the
non-replay/non-matched baselines. Do not merge `main` or advance to M3–M7 without explicit
approval.
