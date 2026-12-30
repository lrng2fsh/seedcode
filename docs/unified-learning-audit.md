# SeedCode unified learning audit

Date: 2026-12-30
Branch: `research/adaptive-neural-graph`
Scope: read-only audit of existing implementations and committed evidence; no training experiment was run, no learning mechanism was changed, and no code was deleted. The frozen M4 protocol/evidence in `docs/evidence/adaptive-neural-graph-m4-full/` and `docs/adaptive-neural-graph-progress.md` are preserved.

## Executive summary

SeedCode contains a rich, largely working set of **software** capabilities—functional tasks, restricted execution, tokenizers, curricula, evolution, meta/research loops, graph persistence, and matched-budget harnesses—but the documented evidence does **not** show functional code mastery on held-out tasks for any of the early neural training variants. Across calibration, recovery V2, structured V2.5, V3 and V4, validation/training loss often falls while independent functional audit pass@1 remains near or at zero. The completed M4 graph benchmark was likewise negative: all arms had zero functional accuracy, retention was undefined, and the adaptive graph arm D did not beat the strongest fixed/accuracy/efficiency baselines.

The strongest reusable assets are the shared functional examination/restricted interpreter stack, the paired-seed/qualification discipline, the frozen-protocol/manifest/rollback infrastructure, and the V4 skill-plan/feedback machinery. The largest unresolved problem is not missing architecture machinery; it is that existing small transformers do not reliably achieve functional mastery, especially composition and transfer. Adding graph growth to V4 is technically feasible but has low expected scientific payoff until a fixed baseline demonstrates learnable functional behavior and the learning bottleneck is diagnosed. The proposed unified direction is therefore **calibration-first, graph-optional**: preserve all existing implementations, build a shared model/checkpoint/evaluation adapter, test `GraphCodeModel` against `TinyCodeModel` in V4 with a four-arm matched experiment, and challenge the assumption that graph growth is the next bottleneck.

## Per-implementation audit

### 1. Learning Calibration V1

**Source and integration points**
- `seedcode/training/calibration.py:24` (`VERSION = "learning-calibration-v1"`), `:28-35` synthetic `Example`/`corpus`, `:74-87` answer-masked encoding, `:89-95` uniform/progressive active levels, `:97-105` validation loss, `:132-148` qualification gate, `:151-166` examination, `:169-222` `run_calibration`.
- CLI: `seedcode/api/cli.py` `calibrate` command.
- Reused evaluation: `seedcode/evaluation/examination.py`, `seedcode/evaluation/restricted_python.py`.
- Evidence: `docs/learning-calibration.md`, `docs/evidence/calibration-180-initial.json`, `calibration-180-replay.json`, `calibration-500-initial.json`, `outputs/calibration-gpu/calibration.json`.

**Capabilities and reusable components**
- Deterministic synthetic supervised completion corpus with disjoint train/validation numeric ranges and instruction wording.
- Answer-only masked loss, padded tensors, uniform versus progressive curriculum, fixed-seed training, initial/final audit comparisons, qualification gate, JSON curves/manifests.
- Reusable patterns: completion-focused objective, curriculum active-level rule, functional gate with per-seed outcomes, audit-after-freeze discipline.

**Actual results**
- CPU 180 steps, 3 seeds, 112,576 parameters: uniform final val loss `1.569`, audit pass@1 `0%`; progressive `1.658`, `0%`; audit syntax `8.3%` vs `20.8%`.
- CPU 500 steps, 114,624 parameters: uniform `1.700` / `0%`; progressive `1.687` / `0%`.
- GPU GTX 1060 (CUDA 11.8) 1,000-step calibration config in `outputs/calibration-gpu/calibration.json`: all uniform/progressive seeds `pass@1=0%` (final val losses roughly `2.0–2.5`), syntax mixed `0–37.5%`; `arm_qualified` false for both.

**What worked / failed**
- Worked: supervised completion loss decreases substantially; tokenizer/data/audit separation and qualification discipline are sound; GPU execution confirmed.
- Failed: lower loss did not translate into functional code generation or audit mastery; progressive curriculum did not establish functional advantage. The corpus is narrow and templates overlap; exact-match diagnostics were zero.

**Compatibility / duplication / unresolved**
- Directly compatible with `TinyCodeModel`; could use the same model adapter as any future model.
- Duplicates answer masking, generation, audit and training loops later reimplemented in recovery/structured/composition/hierarchy.
- Unresolved: validation loss versus functional transfer gap; prompt/representation mismatch; insufficient learning or data/task difficulty; no independent functional mastery baseline.

### 2. Learning Recovery V2

**Source and integration points**
- `seedcode/training/recovery.py:23` version, `:26-43` arm definitions/experiments, `:46-58` `encode_rows` with BOS/EOS/PAD/UNK, `:61-85` bounded greedy generation, `:88-106` diagnostics, `:109-122` audit, `:129-264` `run_recovery`.
- `seedcode/training/recovery_data.py:12-58` reversible tokenizers, `:80-146` corpus; `seedcode/training/hierarchy_plan.py` and V3/V4 reuse this tokenizer/encoding pattern.
- CLI: `seedcode/api/cli.py` `recover`; evidence: `docs/learning-recovery-v2.md`, `docs/evidence/recovery-v2/{memory,data,regularization,selection,termination,tokenizer}.json`, `outputs/v2-gpu-*/recovery.json`.

**Capabilities and reusable components**
- Explicit special tokens, completion-only loss with EOS, exact unmodified generation, bounded context/generation, unsupported/invalid diagnostics.
- Controlled single-factor ablations (EOS, tokenizer, data size, dropout, checkpoint selection), fresh audit after freezing, best/last selection, manifest hashes.
- Reusable fixed-vocabulary `RecoveryTokenizer` and deterministic corpus builders consumed by structured/V3/V4.

**Actual results**
- In-sample memorization: 24/24 exact known functions and EOS stops across six models (sanity only, not generalization).
- CPU 300-step ablations: all 0/48 functional audit; EOS supervision fixed run-on (all 48 EOS stops vs 0/48); code-piece and expanded data improved syntax (8.3%→41.7%, 22.9%→43.8%), dropout 0.1 reduced syntax (50%→18.8%), best/last both selected step 300 (no contrast). All 30 selected models failed gate, 0/480 independent task outcomes.
- GPU tokenizer follow-up in `outputs/v2-gpu-tokenizer`: all seeds `pass@1=0%` for both char and code-piece arms; syntax 12.5–25% char, 0–25% code-piece.

**What worked / failed**
- Worked: diagnostic hygiene, EOS/termination repair, reversible tokenization, manifest/selection isolation. The memorization gate is a good reusable sanity check.
- Failed: no functional code synthesis; syntax improvements did not convert to correctness; checkpoint selection could not differentiate because optima coincided at final step.

**Compatibility / duplication / unresolved**
- Tokenizer/model-agnostic apart from `TinyCodeModel` construction/checkpoint lines (`recovery.py:181-225,253`), which can be adapted through a model adapter.
- Duplicates generation/audit/training code with calibration/structured/composition/hierarchy.
- Unresolved: copy/operation semantics, output length and termination, and general instruction-to-program mapping; no held-out functional success at this scale.

### 3. Structured Learning V2.5

**Source and integration points**
- `seedcode/training/structured.py:25-41` version/tokenizer `StructuredTokenizer`, `:43-66` strict decode gate, `:69-111` prediction/audit/diagnostic, `:114-230` `run_structured`.
- `seedcode/training/structured_data.py:12-32` arms/references, `:35-60` paired conversion and verification, `:63-100` factorized probes.
- `seedcode/training/structured_ir.py:18-207` bounded allowlisted IR parser/compiler/slot resolver/copy labels.
- Evidence: `docs/structured-learning-v25.md`, `docs/evidence/structured-v25/*.json`, `outputs/v25-gpu/structured.json`.

**Capabilities and reusable components**
- Matched Python/IR/copy-selector arms, independently verified IR compiler, strict EOS gate, development-only factorized probes, separate compilation diagnostic, paired prompts/optimizer/budget, selection/audit isolation.
- Reusable IR compiler and lexical slot resolver later extended by V3/V4 action grammars.

**Actual results**
- CPU initial Python-piece config: direct Python 1/48 audit, literal IR 0/48, copy IR 0/48; development copy IR recall 9/18, new number 1/18, new variable 2/18, paraphrase 6/18, new composition 0/18, multi-slot 0/12.
- CPU opcode follow-up: direct 0/48, literal 0/48 (27/48 compiled), copy 2/48 (12/48 compiled); copy IR recall 12/18, new number/variable/paraphrase 4/18 each, new composition/multi-slot 0.
- GPU V2.5 in `outputs/v25-gpu`: all three arms solved `0/48` across all seeds, all unqualified.

**What worked / failed**
- Worked: program verification/compiler harness, copy-slot representation modestly improved development recall/transfer, strict decoding/reporting.
- Failed: no independent functional mastery; composition/multi-slot unsolved; compilation success did not equal semantic correctness; GPU run also zero solved.

**Compatibility / duplication / unresolved**
- Model-agnostic prediction/generation except `TinyCodeModel` construction/load; reusable by graph models through forward logits.
- IR conversion/probe machinery overlaps V3/V4 action/plan tokenizers; duplicated generation and audit wrappers across training modules.
- Unresolved: symbolic representation still requires learning latent operation/slot binding; probes do not transfer to novel compositions; validation loss optima occur before functional gains.

### 4. Compositional Learning V3

**Source and integration points**
- `seedcode/training/composition.py:27-88` version/arms, target/prediction/score/audit, adaptive sampling; `:95-243` `run_composition`.
- `seedcode/training/composition_data.py:22-92` procedural scalar expressions, held-out operator pairs and independent oracles; `seedcode/training/composition_grammar.py:17-148` atomic prefix actions, bounded stack grammar, decoding/generation.
- Evidence: `docs/compositional-learning-v3.md`, `docs/evidence/compositional-v3/*.json`, `outputs/v3-gpu/composition.json`.

**Capabilities and reusable components**
- Matched four-arm representation/sampling experiment, bounded stack grammar with inference-only mask ablation, retained functional/loss checkpoints, selection using held-in development not audit, withheld depth-two composition audit, compute proxies and wall-time logs.
- Reusable `ActionTokenizer`, `Grammar`, `procedural` task generator, and fresh audit seed protocol.

**Actual results**
- CPU (400 updates, 3 seeds): original audit loss/functional best: V2.5 0/48; fixed prefix 14/48 loss-best, 16/48 functional-best (unmasked 6/48); procedural 8/48; adaptive 2/48; all withheld composition 0/72. Fixed prefix was best observed baseline.
- GPU GTX 1060 (`outputs/v3-gpu/composition.json`, verdict recorded in `docs/hierarchical-learning-v4.md`): fixed prefix functional audit 14/48 overall, others lower per docs; all composition 0/72. All arms unqualified.

**What worked / failed**
- Worked: action grammar/mask strongly improved original-audit solve rate relative to raw IR; fixed prefix was the strongest reusable baseline; matched budget/reporting discipline.
- Failed: procedural/adaptive feedback did not improve withheld compositions and underperformed fixed prefix on original tasks; no reserved pairs solved; adaptation and complexity can harm.

**Compatibility / duplication / unresolved**
- Generation/grammar paths are model-agnostic (only logits/device/config), so a graph model can plug in via forward.
- Overlaps V2.5 IR/copy and V4 plan/tree tokenizer/feedback; duplicated training/audit loops.
- Unresolved: closed grammar improves syntax but not semantics; withheld composition remains the key failure; no reason to assume architecture growth alone fixes representation/data bottlenecks.

### 5. Hierarchical Learning V4

**Source and integration points**
- `seedcode/training/hierarchy.py:27-28` version/arms, `:46-70` prediction/score/audit helpers, `:87-180` training loop with V4 mixed corpus, plan/tree labels, probe execution and feedback, `:180-249` trace scoring, checkpoint saves, frozen audit evaluation and qualification.
- `seedcode/training/hierarchy_plan.py:21-31` `HierarchyTokenizer`/fixed skill registry, `:34-59` postorder plan labels, `:62-115` bounded stack `Plan` and decoding, `:119-153` grammar-masked generation, `:156-177` intermediate trace accuracy.
- `seedcode/training/hierarchy_data.py:12-39` independent depth-three composition audit.
- Evidence: `docs/hierarchical-learning-v4.md`, `docs/evidence/hierarchical-v4/{local-cpu,successes}.json`.

**Capabilities and reusable components**
- Learned postorder skill-plan representation plus tree fallback; fixed verified skill registry with stack feasibility checks; bounded trace-informed reweighting using training-only probes; paired four-arm experiment; both loss-best and functional-best checkpoints; three audit suites (original, withheld depth-two, withheld depth-three); skill-memory JSON observations.
- Best reusable primitives: `HierarchyTokenizer`, `Plan`, `plan_label`/`plan_decode`, `generate_plan`, `intermediate_accuracy`, `deep_audit`, `procedural` composition suites, and the probe/feedback protocol.

**Actual results**
- Local CPU (400 steps, 3 seeds, 123,456 params): original audit functional-best: v3-fixed 6/48, v3-mixed 4/48, plan 0/48, plan-feedback 4/48; withheld depth-two 0/72, 0/72, 0/72, 3/72; depth-three 0/72 for every arm. All loss-best depth-two/depth-three zero. Only seed 44 plan-feedback solved held-out compositions (3/24 tasks in that seed); no candidate qualified. All initial models zero. GPU validation was pending/not documented in the V4 evidence.

**What worked / failed**
- Worked: the skill-plan grammar/compiler and training-only trace probes are technically sound and generated a narrow held-out composition signal in one seed/arm; no leakage/audit selection found.
- Failed: plan arms did not beat the matched V3-fixed baseline on original audit; depth-three remained unsolved; trace feedback gave only isolated transfer; no arm qualified.

**Compatibility / duplication / unresolved**
- Model usage is narrow but hard-coded to TinyCodeModel at construction/save/load lines `hierarchy.py:16,140,143-145,188-191,197,225`. Forward-only skill logic (`generate_plan`, `generate_actions`, `Plan`, `Grammar`, probes, scoring) is model-agnostic.
- Duplicates synthetic/procedural corpus, action/plan decoding, audit helpers and training loops from V2.5/V3; checkpoint handling duplicates all other trainers.
- Unresolved: no robust hierarchical/compositional mastery; depth-three failure and single-seed transfer suggest representation/optimization/data bottlenecks rather than graph topology; full GPU V4 evidence not established in docs.

### 6. Recursive Research

**Source and integration points**
- `seedcode/research/controller.py:19-61` content-addressed versions/history/scientific memory, `:97-105` initialize/rollback, `:127-185` `run_research` episodes/budgets, `:187-220` `apply_research` to meta workspace.
- `seedcode/research/judge.py:18-30` budget/work, `:32-91` paired action evaluation/episode, `:93-121` promotion thresholds; `seedcode/research/strategy.py:15-84` bounded Python-subset program compiler/interpreter/curiosity; `seedcode/research/diagnostics.py`.
- Docs/evidence: `docs/recursive-research.md`, `docs/research-adoption-roadmap.md`; prior CI run links/results described there.

**Capabilities and reusable components**
- Content-addressed strategy versions, active pointer, promotion/rollback, isolated allowlisted AST interpreter (never imports/executes arbitrary source), scientific memory, paired episode/baseline comparisons including random/fixed/challenger, query-budget matching, parameter-token charging including cached references, independent audit seeds.
- Reusable governance/versioning/evidence patterns for any future unified experiment; restricted language isolation is a strong safety model.

**Actual results**
- Documented CPU research round (`run 50512171215`, 156 s): all four strategies had zero qualified discoveries and zero research efficiency; challenger rejected. A prior second research run (`50514529964`, 554.526 s) also recorded zero qualified discoveries/efficiency and challenger rejection. Regression/unit tests validate mechanics; synthetic promotion fixtures are logic tests, not scientific gains.

**What worked / failed**
- Worked: bounded search, provenance/rollback, query budgets, negative-result preservation, isolation.
- Failed experimentally: no discovered learning-policy improvement; policy catalog finite; baseline learning at zero functional floor means outer-loop search has no signal to optimize.

**Compatibility / duplication / unresolved**
- Operates on meta-evolution policies, not model internals; compatible with unified harness as a governance layer but currently coupled to `ExperimentConfig`/`Meta` formats.
- Duplicates budget/promotion/versioning concepts already emerging in M3/M4 artifact/budgeting: could consolidate manifests/pointers/acceptance metrics, though research budget semantics differ.
- Unresolved: no positive discovery signal; evaluation tasks reused/public; exact FLOP accounting absent; policy search cannot be tested meaningfully until base learning produces nonzero functional scores.

### 7. Meta-Evolution

**Source and integration points**
- `seedcode/meta/controller.py:19-125` provenance/locks/versioning/rollback/`run_meta`, `:125-...` round execution.
- `seedcode/meta/experiment.py:19-45` budget validation (sequential plain transformer only, no adapters/islands/etc.), `:47-69` paired initial genomes, `:71-115` arm trials/champion audit/parameter-token accounting, `:117-174` progress rate and promotion gate.
- `seedcode/meta/policy.py:34-136` allowlisted policy validation/application, bounded heuristic proposals, inert code-proposal staging.
- Docs: `docs/meta-evolution.md`; CLI `meta-init`, `meta-run`, `meta-status`, `meta-rollback`, `meta-stage-code`.

**Capabilities and reusable components**
- Paired multi-generation policy trials, common starting populations, fixed development selection + fresh audit, cost/cap/retention/regression gates, immutable config versions and rollback, proposal validation as data, review-only code staging, transaction-safe workspace lock.
- Reusable: paired trial structure, artifact/version policy and safe staging are directly applicable to unified comparative experiments.

**Actual results**
- Documentation specifies conservative gates and reports no measured positive promotion in the committed evidence; no dedicated raw meta-run evidence JSON is committed alongside the other V1–V4 evidence. The meta/research loop is therefore **software-validated but not empirically positive** in the available repository evidence. M4/M4.1/M3 tests verify artifact/rollback mechanics, not policy improvement.

**What worked / failed**
- Worked: policy/data safety boundary, reproducibility, rollback, paired trial accounting.
- Failed/unproven: no evidence of policy improvement; trials constrained to plain sequential TinyCodeModel; all-zero functional floor prevents meaningful outer-loop promotion.

**Compatibility / duplication / unresolved**
- `meta/experiment.py` uses `ExperimentManager`/`EvolutionEngine`/TinyCodeModel-specific checkpoint reading (`audit_checkpoint` line 71–80), so GraphCodeModel/V4 integration is not automatic.
- Duplicates outer-loop paired-seed/promotion/versioning/budget logic with recursive research and portions of M4 screening.
- Unresolved: no positive policy signal; source-code proposals are staged only; no exact FLOP or graph/V4 support.

### 8. Adaptive Neural Graph M1–M4 (and M4.1 design)

**Source and integration points**
- Core: `seedcode/neural_graph/schema.py` (v2 immutable spec/canonical JSON/migration), `validation.py` (allowlisted DAG/ports/reachability/5M budget), `nodes.py`, `compiler.py`, `model.py` (`GraphCodeModel` wrapper/tied head/from_transformer parity), `mutation.py`/`morphism.py` (function-preserving identity block/adapter growth and deterministic records), `persistence.py` (legacy `.pt` + immutable safetensors artifacts/manifests/atomic writes/lineage), `artifact_index.py`, `optimizer_state.py` (stable IDs/AdamW migration/reset), `interval_trainer.py` (interval layout, transaction, checkpoints/resume/fingerprints), `budgets.py` (resource budgets/attention-aware proxies).
- M4: `seedcode/experiments/adaptive_graph/{protocol,data,evaluation,arms,benchmark}.py`; CLI `graph-init/graph-run/graph-resume/graph-report`; frozen protocol/evidence `docs/adaptive-neural-graph-progress.md`, `docs/adaptive-neural-graph-spec.md`, `docs/evidence/adaptive-neural-graph-m4-full/`.
- M4.1 (specified/implemented but not full-run): `docs/adaptive-neural-graph-m4.1-*.md`, `seedcode/experiments/adaptive_graph/m41/*` (five synthetic families, progressive mastery, six growth/migration/conventional arms, diagnostics, budgeted smoke tests only).

**Actual results**
- M1–M3 software/integration gates passed: exact TinyCodeModel model logits/loss/gradient/optimizer parity, growth parity, persistent immutable artifacts/manifests/lineage/rollback, optimizer migration/reset and trainer resume tests; CUDA smoke confirmed parity. No claim of functional learning improvement from M1–M3 alone.
- M4 full three-seed GTX 1060 experiment (protocol `f0cf59eee6aba387…`, 18 runs, 200 steps, 1.034×10¹² parameter-tokens, 1.789×10¹³ attention-aware FLOP proxy, peak CUDA 82.31 MB, exact cost reconciliation and matched-compute tolerance pass): all arms had zero functional accuracy/retention undefined. Best accuracy baseline C final val loss `2.2713`; random-init E `2.9697`; graph D `2.2996`; D efficiency `0.0387` vs strongest efficiency baseline A `0.0619` (relative −37.4%, 0/3 positive paired efficiency seeds), gate not qualified. Fixed B and graph-wrapper F had identical losses/FLOP proxies per seed but F had higher wall time (50.42 vs 46.80 s mean). This is strong negative evidence for graph growth's functional advantage at this scale.

**What worked / failed**
- Worked: graph wrapper parity, function-preserving growth, deterministic canonical specs/morphisms, safetensors/atomic versioning/lineage/rollback, optimizer migration controls, budgets, matched protocol/fingerprints, cost accounting, report reproducibility.
- Failed: no functional mastery or efficiency advantage in M4; training loss improved but functional/retention metrics zero/undefined. M4.1 is designed to diagnose mastery/bottlenecks before growth.

**Compatibility / duplication / unresolved**
- `GraphCodeModel` is forward/config/API-compatible with `TinyCodeModel` (`model.py:29-107`), including `param_count`, `forward(idx,targets)`, `generate`, `save/load`; graph-specific state keys differ (`node_modules.block_i.*` vs `blocks.i.*`). M3 legacy `.pt` + M4 artifact persistence offers both compatibility and stronger integrity.
- Duplicates data/tokenizer/evaluation/training/audit machinery from V1–V4 in M4/M4.1; opportunities exist for shared model adapter, evaluation/fingerprinting and budget/reporting utilities.
- Unresolved: functional learning failure, graph representation overhead without accuracy benefit, growth trigger design, and whether richer representation/curriculum/data rather than topology is the right direction.

## Cross-cutting compatibility, duplication and integration issues

1. **Shared model concepts are mostly compatible**: `GraphCodeModel` implements `forward(idx,targets=None)`, `config`, `param_count`, `save/load`, and `model_generator`/`examine` only need logits/config. However checkpoint dispatch is split between `TinyCodeModel.save/load` (`models/transformer.py:141-152`) and `GraphCodeModel.save/load`/M3 artifacts; V4 `hierarchy.py` hard-codes Tiny model construction/save/load at lines 16,140,143-145,188-191,197,225.
2. **Duplicated training/audit/corpus code**: calibration, recovery, structured, composition, hierarchy and meta each implement own optimizer loop, generation/decoding gate, checkpoint selection and audit runner. Common reusable primitives exist in `evaluation/examination.py`, `evaluation/restricted_python.py`, `training/recovery.py` (`encode_rows`, `digest`), `training/composition_data.py` (`procedural`), `training/hierarchy_data.py` (`deep_audit`), and `training/hierarchy_plan.py` (`Plan`, `Grammar`, `generate_plan`).
3. **Tokenizer/split leak safeguards** are implemented repeatedly and sometimes differ (fixed vocabulary vs training-only; ASCII vs char vs action tokens); any unified harness must carry tokenizer fingerprint and audit prompts strictly separate from training/selection as M4 already does.
4. **M4 architecture is reusable governance**: manifest self-hashes, atomic files, frozen protocol/seed freezes, matched compute/fingerprint checks, cost reconciliation and paired uncertainty reporting can wrap V4/GraphCodeModel without changing the skill-learning mechanics.
5. **Unresolved evidence issue**: nearly all neural arms fail functional exams at or near zero; the V3 fixed-prefix arm and V4 plan-feedback narrow held-out composition win are the only positive signals. Outer meta/research loops cannot demonstrate improvement when the inner learning signal is zero.

## V4 compatibility investigation: can V4 use GraphCodeModel?

**Verdict: technically feasible without redesigning V4's skill-learning mechanisms, but not yet scientifically justified as a default.**

**Model-agnostic V4 components (no change required):**
- `HierarchyTokenizer`, `ActionTokenizer`, `Plan`, `Grammar`, `plan_label`, `plan_decode`, `generate_plan`, `generate_actions`, `intermediate_accuracy` in `hierarchy_plan.py`, `composition_grammar.py`, `structured_ir.py`.
- Probe/feedback logic, development selection, audit scoring (`examine`, `score_task`), skill-memory observation, all use only model logits/forward and tokenizer; they do not inspect `TinyCodeModel.blocks`.
- GraphCodeModel exposes identical `config.context_length`, `config.vocab_size`, `param_count`, device from parameters, and `forward` output shape/logits. Therefore masks, slot/action logits, trace scoring and inspection work unchanged.

**Required integration changes (small adapter surface):**
1. Replace direct `TinyCodeModel(cfg)` at `hierarchy.py:140` with a model factory (`tiny` or `GraphCodeModel.from_transformer(base_tiny)` seeded from the same base weights) to keep paired initial weights.
2. Replace direct saves at `hierarchy.py:143-145,188-191,197` and loads at `:225` with a uniform checkpoint helper that writes model type/graph hash/config and dispatches `TinyCodeModel.load` vs `GraphCodeModel.load`/M3 artifact loader. Existing `TinyCodeModel.load(path)` cannot load graph `.pt` payloads; using M3 `GraphArtifactStore` adds tied-weight/safetensors/hash guarantees but requires optional `safetensors`.
3. Record model type, graph/topology/version, tokenizer fingerprint, training compute and checkpoint selection metadata in each arm result/manifest; ensure audit loops use frozen checkpoint loader and never train on audit.
4. For graph growth arms, add scheduled/performance-triggered `apply_morphism` identity-block growth (and optional targeted adapter growth) at frozen interval boundaries with optimizer migration or reset control; preserve skill-plan probe/feedback code untouched. `GraphCodeModel` state keys differ (`node_modules.*`), so optimizers must be rebuilt/migrated by parameter IDs or freshly initialized; never reuse Tiny parameter state by positional assumption.
5. Preserve fixed-topology graph control (B) to measure wrapper overhead and initialization parity; fixed graph should match Tiny eval outputs/params at initialization and should be checked on a small fixed batch before longer training.

**Compatibility risks:**
- Checkpoint API mismatch described above; naive `TinyCodeModel.load` in V4 audit will fail on graph checkpoints unless adapted.
- Graph execution dispatches through `ModuleDict` topological order; wall-time overhead was observed in M4 even with identical losses; matched compute/wall accounting and overhead control are mandatory.
- Structural growth changes parameter count/config layers mid-training; any V4 feedback/selection code that assumes constant parameter count for compute normalization or checkpoint loading must use actual parameter tokens/graph manifests.
- V4's action-token vocabulary is fixed; graph wrapper config must inherit exact `vocab_size` from tokenizer; graph spec `model_config.num_layers` metadata vs topology synchronization must use actual block count.

**Bottom line:** GraphCodeModel supports V4's skill mechanics cleanly at the forward/interface level; only construction, checkpoint dispatch, model metadata and growth hooks need work. However, without evidence that a fixed model reaches functional mastery, graph growth is a speculative added variable.

## Critical challenge to the proposed architecture

The accumulated evidence argues against treating “V4 + graph growth” as the next presumed architectural improvement:

- Calibration/recovery/V2.5/V3/V4 all show the same pattern: training/validation objectives can improve while independent functional pass@1 remains zero or very low; only isolated V3/V4 successes exist.
- M4's full graph benchmark directly tested graph growth and found **negative** results: functional accuracy zero, undefined retention, D worse than fixed/accuracy/efficiency baselines, graph wrapper F identical accuracy to B with extra wall cost.
- V4 plan-feedback's only held-out composition successes (3/72 depth-two, all in seed 44) did not beat the matched V3-fixed original-audit baseline (6/48 vs 4/48) and had zero depth-three success.
- Therefore a better immediate direction is **unified learning calibration and diagnosis first**: share the existing functional/exam infrastructure, establish a fixed small transformer that achieves explicit mastery on simple synthetic tasks (M4.1), diagnose representation/optimization/data failure, and preserve strong fixed baselines. Only then test graph growth as a controlled alternative under matched budgets. The four-arm experiment should be treated as a falsification test, not a promotion path.

## Unresolved scientific problems

1. **Functional transfer gap:** loss/train improvements do not produce executable/functional correctness.
2. **Composition and depth:** withheld operator pairs and depth-three problems remain unsolved across V3/V4; multi-slot and novel composition unsolved in V2.5.
3. **Representation/action binding:** fixed prefix beats adaptive/plan arms on original audit; plan feedback yields only isolated transfer; better decoding/representation may matter more than topology.
4. **Evaluate/select confounding:** best validation/loss checkpoints do not guarantee functional best; checkpoint selection criteria must remain task-specific and pre-registered.
5. **Compute accounting:** historical comparisons use parameter×token proxies and differing configurations; future unified experiments need attention-aware proxies, matched token/compute budgets and wall/disk/memory records.
6. **Outer-loop signal:** recursive research/meta-evolution cannot demonstrate policy improvement while inner functional scores are zero.
7. **Data uniqueness/leakage:** public task families and repeated templates; fresh audit/final seeds alone do not eliminate overfitting unless protocols are frozen and untouched.
