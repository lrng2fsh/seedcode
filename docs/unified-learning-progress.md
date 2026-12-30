# SeedCode unified learning progress and handoff

Date: 2026-12-30
Branch: `research/adaptive-neural-graph`
Status: comprehensive read-only audit and unified specification completed; **no new learning mechanisms implemented, no training experiments executed, no existing code deleted, no M5 work started, and no merge into `main`**. All existing implementations, tests, frozen M4 protocol and evidence are preserved.

## Deliverables
- `docs/unified-learning-audit.md` — capabilities, actual evidence, mechanisms, compatibility, duplication, unresolved problems and V4/GraphCodeModel investigation across Calibration V1, Recovery V2, Structured V2.5, Composition V3, Hierarchy V4, Recursive Research, Meta-Evolution and Adaptive Neural Graph M1–M4 (plus M4.1 design).
- `docs/unified-learning-spec.md` — unified compatibility contract, controlled four-arm V4/graph experiment, matched-budget methodology, implementation milestones and acceptance criteria, and critical architecture challenge.
- `docs/unified-learning-progress.md` — this status/handoff record.

## Audit findings summary (see audit document for source references and tables)
- **Reusable foundation:** shared functional examination/restricted interpreter (`seedcode/evaluation/examination.py`, `restricted_python.py`), tokenizer/data builders (`recovery_data.py`, `structured_data.py`, `composition_data.py`), V4 skill-plan/grammar/probe mechanics (`hierarchy.py`, `hierarchy_plan.py`, `hierarchy_data.py`), M3 artifact/optimizer/budget/persistence layer (`seedcode/neural_graph/`), M4/M4.1 frozen-protocol and matched-budget infrastructure (`seedcode/experiments/adaptive_graph/`), and governance/versioning patterns (`research/controller.py`, `meta/controller.py`).
- **Documented scientific results:** Calibration V1 and Recovery V2 produced zero independent audit functional pass@1 despite validation loss declines; EOS supervision fixed termination diagnostics but not correctness. Structured V2.5 CPU/GPU produced 0–2/48 audit solves (copy IR modest development recall, zero composition/multi-slot), all unqualified. V3 fixed-prefix was the strongest observed original-audit baseline (CPU 16/48, GPU noted 14/48) but all withheld depth-two compositions were 0/72. V4 plan-feedback achieved 4/48 original audit and isolated 3/72 depth-two held-out solves from one seed, with 0/72 depth-three and no qualification. Recursive Research CI rounds had zero qualified discoveries/efficiency and rejected challengers. Meta-evolution has conservative paired gates/tests but no committed positive empirical promotion evidence; inner functional floor is zero. M4 full three-seed GPU experiment was negative: all functional/accuracy suites zero, retention undefined, adaptive graph D had no efficiency advantage vs strongest baselines (`docs/evidence/adaptive-neural-graph-m4-full/findings.md`). M4.1 is implemented/spec/tested only; full experiment not run.
- **V4/GraphCodeModel verdict:** technically feasible with a small adapter. V4 skill-plan/tokenizer/probe/audit code is forward/logit/tokenizer-based and does not access `TinyCodeModel.blocks`; only construction/save/load lines in `hierarchy.py` (16,140,143-145,188-191,197,225) require model-factory/checkpoint dispatch. Checkpoint formats, graph state keys, paired initialization and growth hooks are the compatibility risks; wrapper overhead and compute accounting must be measured.
- **Scientific challenge:** the evidence favors calibration-first and strong fixed baselines before graph growth; M4 negative graph-growth evidence and zero functional floors across V1–V4 mean the proposed V4+graph architecture should be an exploratory falsification test, not a presumed next step.

## Decisions made
1. Preserve the original M4 frozen protocol and negative evidence; do not reuse previous M4 audit tasks/results or previous V4 audit seed for a future unified experiment.
2. Design a four-arm controlled V4 study:
   - A: original V4 plan-feedback (`TinyCodeModel`).
   - B: V4 with fixed `GraphCodeModel` paired from the same base weights.
   - C: V4 with function-preserving scheduled graph growth.
   - D: V4 with performance-triggered graph growth (development-only trigger, no audit feedback).
3. Use paired seeds 42/43/44, fresh development/audit/final seeds/data with frozen protocol/fingerprints, matched parameter-token/attention-aware FLOP budgets, full cost accounting, functional metrics, retention defined only when reference solves tasks, and uncertainty reporting.
4. Do not implement the U1–U4 milestones or run the full experiment until independent review approves the audit/spec.

## Proposed implementation tracker (not started)
- [ ] U1 shared model adapter/checkpoint dispatch and Tiny-vs-Graph V4 parity tests
- [ ] U2 opt-in V4 four-arm harness with graph growth policies and frozen protocol
- [ ] U3 CPU/CUDA smoke evidence and regression suite
- [ ] U4 (future, separately authorized) full paired experiment on GTX 1060
- [ ] No M5/M6/M4.1 full-experiment execution or `main` merge without review

## Environment and verification note
- Audit was read-only over the local repository and committed documentation/evidence; no training or smoke experiment was executed for this task. Existing prior evidence (including 236 regression tests from M4.1 implementation, M4 CPU/CUDA smoke and full M4 GPU run) remains as documented in `docs/adaptive-neural-graph-progress.md` and `docs/adaptive-neural-graph-m4.1-progress.md`.

## Next action
Stop for independent review of `docs/unified-learning-audit.md` and `docs/unified-learning-spec.md`. Do not implement new mechanisms, execute training experiments, delete existing code, change the frozen M4 protocol/evidence, start M5 or merge `main` until review approval.
