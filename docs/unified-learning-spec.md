# SeedCode unified learning specification — V4/Graphed V4 controlled study

Date: 2026-12-30
Status: design specification for independent review; **not implemented** and no training experiment authorized by this document.

## Purpose

Consolidate the existing SeedCode research capabilities without discarding evidence, and establish a controlled, matched-budget study of whether hierarchical skill learning (V4) benefits from `GraphCodeModel` representation and structural growth. Preserve all existing implementations, tests, frozen M4 protocol and experimental evidence (including all negative results). Do not implement new learning mechanisms in this specification phase, execute training experiments, delete code, start M5, or merge into `main`.

## Existing capabilities to reuse (no reinvention)

- **Evaluation/judge foundation**: `seedcode/evaluation/examination.py` (`make_suite`, `examine`, `fingerprint`, `model_generator`, `write_report`), `seedcode/evaluation/restricted_python.py` (safe function parsing/execution), `seedcode/evaluation/fitness.py`.
- **M4.1 calibration harness**: `seedcode/experiments/adaptive_graph/m41/` (`tasks.py`, `protocol.py`, `growth.py`, `runner.py`) for synthetic family/mini-curriculum patterns, paired budgets, diagnostics and reports; its protocol/freeze/risk patterns are reusable, not necessarily its exact tasks.
- **V4 hierarchical skill machinery**: `seedcode/training/hierarchy.py` (`run_hierarchy`, `score_rows`, `audit`, trace feedback), `seedcode/training/hierarchy_plan.py` (`HierarchyTokenizer`, `Plan`, `plan_label`, `plan_decode`, `generate_plan`, `intermediate_accuracy`), `seedcode/training/hierarchy_data.py` (`deep_audit`), `seedcode/training/composition_data.py` (`procedural`), `seedcode/training/composition_grammar.py` (`ActionTokenizer`, `Grammar`).
- **Graph model/persistence layer**: `seedcode/neural_graph/model.py` (`GraphCodeModel`, `from_transformer`), `schema.py`, `compiler.py`, `validation.py`, `morphism.py`, `mutation.py`, `persistence.py`, `artifact_store`/M3 artifacts, `optimizer_state.py`, `interval_trainer.py`, `budgets.py`.
- **M4 benchmark infrastructure**: `seedcode/experiments/adaptive_graph/{protocol,data,evaluation,arms,benchmark}.py` for frozen self-hashing protocol, paired seeds, matched-compute tolerance, cost reconciliation, report generation.
- **Governance/versioning lessons**: `seedcode/research/controller.py` and `seedcode/meta/controller.py` content-addressed version/rollback and restricted-source safety; do not expose audit data/arbitrary execution.

## Compatibility contract for V4 on GraphCodeModel

Model interface requirements used by V4:
- `forward(idx, targets=None) -> (logits, loss)` over `[B,T]` inputs, respecting causal masks/context/vocab from `config`.
- `config.context_length`, `config.vocab_size`, `config.hidden_size`, `config.num_layers`/topology; `param_count()`; device/dtype moved together; `eval()/train()`.
- V4's `HierarchyTokenizer`/`Plan`/`Grammar`/`generate_plan`/`generate_actions` and probes must remain untouched in semantics; they operate only on logits/tokenizer.
- Checkpoint adapter must persist model kind, config/tokenizer/graph fingerprints, and allow deterministic frozen-model reload after training:
  - Conventional `TinyCodeModel`: `TinyCodeModel.save`/`load` (`seedcode/models/transformer.py:141-152`).
  - `GraphCodeModel`: legacy `.pt` (`seedcode/neural_graph/persistence.py:164-211`) or immutable safetensors artifacts/manifests (`persistence.py` / `GraphArtifactStore`); use artifact metadata when available.
  - Initialization pairing: build a seeded base `TinyCodeModel` and convert once with `GraphCodeModel.from_transformer(base_tiny)` so paired Tiny/graph models start with identical parameters/tying (M1 parity contract). Avoid independently initialized GraphCodeModel weights.
- Growth hooks:
  - Scheduled growth: at fixed update boundaries, insert function-preserving zero-output transformer blocks via `apply_morphism`/`insert_identity_block`; migrate AdamW state for unchanged stable IDs and initialize new parameters normally (`optimizer_state.py`), or include explicit reset control.
  - Performance-triggered growth: trigger only from frozen development functional/mastery/plateau rule (same rule for all growth arms), never audit/final; cap growth events and 5M parameter budget.
- Compatibility issues to resolve in implementation:
  1. V4 hard-codes `TinyCodeModel` at `hierarchy.py:16,140,143-145,188-191,197,225`; replace with model factory and checkpoint adapter without changing skill-plan logic.
  2. `TinyCodeModel.load` cannot load graph checkpoints; dispatcher must inspect model kind or run metadata.
  3. Graph state keys (`node_modules.block_i.*`) differ from Tiny (`blocks.i.*`); do not copy optimizer state by positional index across model types—use stable parameter IDs.
  4. Graph wrapper can add wall-time overhead even with identical logits (M4 B vs F); record wall time, attention-aware FLOP proxy, peak memory and compare controls.
  5. Growth changes parameter count; compute accounting must charge actual per-step parameter×tokens and evaluation cost, not assume constant parameters.
  6. V4 action-plan probe/feedback code uses model outputs only; no `TinyCodeModel.blocks` access exists in `hierarchy.py`/`hierarchy_plan.py`, reducing migration risk.

## Controlled four-arm experiment

All arms use the same V4 skill-plan/tree mechanism, data/content splits, tokenizer, initial seed base, optimizer settings, batch/context, update/evaluation cadence and frozen development selection; fresh corpus/audit/final seeds are generated and frozen before training. Existing previous V4 audit results/seeds (including `1655390178`) are not reused or tuned against.

- **A — Original V4**: existing V4 plan-feedback pipeline with `TinyCodeModel` (the original V4 skill-plan/tree + bounded trace-feedback mechanism). Keep V3-fixed/plan checkpoints as diagnostic references, not additional primary arms.
- **B — V4 fixed neural graph**: same V4 skill mechanics with `GraphCodeModel` fixed at the same topology/parameter count as A, initialized via `GraphCodeModel.from_transformer` from the paired base Tiny weights; no structural growth.
- **C — V4 function-preserving scheduled graph growth**: B plus scheduled zero-output-projection identity-block growth at pre-registered update boundaries; same planned growth count/timing for every seed; optimizer state migrated for unchanged stable IDs; new parameters fresh.
- **D — V4 performance-triggered graph growth**: B plus growth triggered by a pre-registered development-only performance/plateau rule (e.g., development functional mastery/validation improvement below threshold for N probes); cap growth events; no audit/final feedback; same optimizer migration rule and compute cap as C.

### Data, freshness and leakage controls

- Reuse V4 skill families/task generators (`procedural`, `deep_audit`, `examine` four-family suite) with **fresh** development/audit/final seeds and fresh source corpus seeds generated at protocol freeze; record fingerprints of all data/tokenizers/task suites in a frozen protocol JSON (M4 pattern).
- Original train/validation/development data may use V3/V4 mixed corpus generation (`structured_data.references`, `composition_data.procedural("train",...)`) with new seeds for this study; never use previous M4 audit tasks/results or previous V4 audit seeds for model selection.
- Split before tokenization/windowing; deduplicate prompts/tasks; verify no prompt overlap between train/development/audit/final; training-only tokenizer/vocab fingerprint fixed and shared by all arms; V4 fixed action vocabulary must match graph config `vocab_size`.
- Freeze protocol and checkpoints before any audit/final evaluation; separate development selection from audit; final suite untouched until all models frozen. No audit-derived feedback, growth trigger, early stopping or hyperparameter selection.

### Matched computational budgets and paired design

- Paired training seeds: 42, 43, 44 (same paired comparisons for all four arms; three seeds exploratory; paired differences reported with descriptive uncertainty, not significance claims).
- Match parameter-token budget and attention-aware FLOP proxy across arms; use the same input-token budget, max updates, batch size 16/context 192 (or a pre-registered smaller pilot), optimizer/lr/schedule, evaluation cadence and parameter cap (5M). Stop arms at shared parameter-token/FLOP cap or max steps; charge all training/selection/evaluation costs (including generation recomputation) and report actual compute per arm/seed.
- Keep training data order/task sampling identical across arms where possible (V4 plan-feedback and probes use the same RNG streams/seed); any arm-specific growth must be charged and logged.
- Record wall time, peak CUDA/process memory, disk/footprint, token vs processed-context tokens, parameter count over time/events, and complete cost reconciliation (reuse M4 accounting conventions).
- Evaluate initial, loss-best and functional-best/selected checkpoints on independent suites; retention is `null`/undefined if initial/reference solved zero tasks and cannot satisfy a retention claim.

### Functional metrics and analysis

- Primary: original independent four-family functional audit pass@1 (`examine`) for selected checkpoint; secondary: withheld depth-two compositions (`procedural("audit", fresh seed, 24)`), withheld depth-three (`deep_audit(fresh seed ^ constant, 24)`), per-skill pass rates, case-pass rate, syntax/compile/validity, decode/stop status, prompt coverage/unsupported tasks.
- Additional learning diagnostics: development functional accuracy/trace accuracy, training/validation loss curves, failure categories, compute-to-mastery (if threshold defined), retention on previously mastered tasks, parameter efficiency, generalization gaps; paired per-seed differences and aggregates/uncertainty.
- Compare A vs B (graph wrapper representation effect at fixed topology); B vs C (scheduled growth effect); B vs D (performance-triggered growth effect); C vs D (trigger policy effect); fixed V3-style diagnostic references if useful but not substituting for the four arms.
- Gate is exploratory and pre-registered: no automatic promotion, no RSI claim; negative/null outcomes preserved.

## Implementation milestones and acceptance criteria

**Milestone U1 — Shared model adapter and V4 checkpoint parity (no new learning algorithms)**
- Implement a helper module (proposed `seedcode/experiments/unified/model_adapter.py` or in `seedcode/neural_graph`) with factory/checkpoint save/load dispatch for Tiny and Graph, metadata/version handling and paired initialization.
- Acceptance: existing full tests stay green; on fixed inputs, `TinyCodeModel` vs `GraphCodeModel.from_transformer` logits/loss/gradient/one-step parity within existing M1 tolerances; V4 `plan_label`/`generate_plan` outputs and probe scores identical across model types at identical weights; save/load roundtrip preserves tied weights and evaluation outputs; graph checkpoints never require unavailable optional deps for legacy path; no changes to audit/gold data.

**Milestone U2 — V4 arm harness with B/C/D controls**
- Add opt-in V4 protocol/CLI/harness reusing `hierarchy.py`/`hierarchy_plan.py`/`hierarchy_data.py` without changing original default V4 behavior; add model-type switch, growth policy hooks, frozen protocol/manifest/budget/cost accounting and paired seed protocol.
- Acceptance: CPU/CUDA smoke tests run all four arms on tiny/finite configs; A remains backward-compatible; B/C/D preserve skill-plan outputs/probes; growth events are transactional/recorded; audit tasks never enter training/probes/growth decisions; fresh split prompts are disjoint and fingerprinted; all current 236 tests pass.

**Milestone U3 — Validation/smoke evidence**
- Run small CPU/CUDA smoke only with tiny config and report metrics; document exact commands/results/limitations; no full experiment.
- Acceptance: smoke produces machine-readable per-arm/per-seed results, functional prompt coverage/unsupported tasks, cost reconciliation, growth/migration records, checkpoint reload verification and clear negative/inconclusive flags; test suite passes on CPU and CUDA.

**Milestone U4 — Full experiment authorization (future; not part of this task)**
- Review smoke evidence and freeze the four-arm protocol/config; run fresh paired seeds 42–44 on GTX 1060 under approved budgets; no audit tuning.
- Acceptance: protocol hash frozen before training; all arms completed or explicitly reported; paired functional metrics/retention/uncertainty/cost reconciliation valid; comparisons marked invalid if matched compute tolerance/coverage fails; report/committed evidence under `docs/evidence/...`; stop for independent review before any promotion/M5.

## Critical architecture challenge / recommended priority

The audit evidence does not justify assuming that GraphCodeModel or structural growth will solve the main failure. Calibration, recovery V2, structured V2.5, V3 and V4 all show weak or zero independent functional mastery; M4 graph growth produced negative results (zero functional accuracy, undefined retention, no efficiency advantage; graph wrapper exact parity but extra wall time). The stronger immediate priority is:

1. Establish a fixed small transformer that achieves explicit functional mastery on simple synthetic tasks via the existing M4.1/calibration machinery, with bottleneck diagnostics.
2. Consolidate shared evaluation/tokenizer/checkpoint/budget infrastructure instead of adding more divergent training loops.
3. Run the controlled V4 graph study as an exploratory falsification test only after a fixed baseline is functional; keep V3 fixed-prefix and original V4 as strong baselines, and do not promote graph architecture based on representation hypotheses alone.

## Non-goals and guardrails

- No implementation of new learning mechanisms in this phase; no full training experiment executed; no code deletion.
- No M5/continual-learning/curiosity/RSI implementation, no `main` merge, no automatic promotion.
- Preserve frozen M4 protocol/evidence, original V4 defaults and all existing tests/APIs.
- Never expose audit/final tasks/seeds to training, probes, selection or proposers; never execute generated code outside the restricted interpreter; never claim efficiency from equal steps alone.
