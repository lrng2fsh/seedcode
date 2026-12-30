# Teacher-guided learning — architecture and component audit

Date: 2026-12-30
Branch: `research/adaptive-neural-graph`

## Reused existing components

- **Model and training:** `seedcode/models/transformer.py` (`TinyCodeModel`), fixed ~117K configuration from M4.2, answer-masked encoding utilities from M4.3 `encode_text_pair`, and the training step/cost patterns used in M4.2/M4.3. No new general-purpose learning engine.
- **Optimizer state:** `seedcode/neural_graph/optimizer_state.py` (`create_adamw_optimizer`) for stable parameter ordering and AdamW state persistence.
- **Atomic persistence and verification:** `seedcode/neural_graph/persistence.py` (`_atomic_write`, `_atomic_write_json`, `compute_manifest_sha256`), tokenizer checksums and checkpoint manifests.
- **Deterministic checks/evaluation:** M4.3 benchmark solvers and `greedy_answer`; `seedcode/evaluation/examination.py` and `restricted_python.py` remain the existing functional examination/execution infrastructure.
- **Skills/grammar:** V3 `composition_grammar.py` (`ActionTokenizer`, `Grammar`) and V4 `hierarchy_plan.py` (`Plan`, `HierarchyTokenizer`) remain available for future teacher-selected lessons, but T1 student lessons use direct text/functional examples.
- **Scientific memory/research:** `seedcode/research/controller.py` provides scientific-memory and recursive-research conventions; the T1 teacher workspace uses a separate simple hypothesis/outcome JSONL log to avoid coupling to the older controller.
- **Graph checkpoints:** `seedcode/neural_graph` artifact/persistence and growth code remain intact but graph growth is disabled by T1 capability flags and disabled proposal methods.

## Student workspace layout

```
workspace/
  workspace.json          # schema, branch heads, tokenizer hash, budgets, history, capabilities
  tokenizer.json          # fixed tokenizer identity, never retokenized
  mastery.json            # demonstrated vs unverified profile
  hypotheses.jsonl        # teacher hypotheses and recorded outcomes
  lessons/<id>.json       # verified lesson submissions
  checkpoints/<version>/
    model.pt              # TinyCodeModel config/state + parent lineage metadata
    optimizer.pt          # AdamW state
    rng.pt                # Python, NumPy, Torch and CUDA RNG state
    lineage.json          # hashes, parent version, branch, lesson ids, label
```

`workspace.json` records branches as named pointers to immutable checkpoint versions. Continuing training starts from the active branch head, loads its optimizer and RNG state, and writes a new version with `parent_version` set to the previous head. `branch` creates a new branch pointer at the current head; `restore` moves a branch pointer to an existing version. No API silently resets the student.

## Teacher-facing API (`PersistentStudent`)

- `initialize(workspace, seed, device)` — create fresh workspace and initial checkpoint.
- `status()` — state/capabilities/tokenizer/branch/head/history/mastery summary.
- `evaluate_development()` — teacher-visible development exact-match evaluation.
- `diagnose_failures(limit)` — representative development failure examples.
- `submit_lesson(...)` — verified lesson with evidence and tokenizer validation.
- `train(max_steps, max_parameter_tokens, max_wall_seconds, ...)` — continue training existing weights; enforce budgets; save new version.
- `inspect_gradients()` / `learning_curves()` — gradient norms, loss/curves history.
- `evaluate_lessons()` — evaluate newly submitted skills.
- `save_checkpoint()`, `branch()`, `activate_branch()`, `restore()`, `lineage()`.
- `set_teacher_budget()`, `record_hypothesis()`, `record_hypothesis_outcome()`.
- `propose_graph_growth()`, `propose_pruning()`, `propose_selective_freezing()` — explicit `NotImplementedError` while disabled.

Minimal CLI: `python -m seedcode.teaching.cli {init,status,lesson,train,examine-dev,diagnose,gradients,budget,hypothesis,outcome,branch,restore,save} ...` wraps the same API.

## Isolation, mastery and budgets

- Only development and lesson evaluation are exposed. `_evaluate_examples` rejects audit/final, and no audit/final dataset path is passed into the student workspace.
- Submitted lessons need non-empty verification evidence and characters covered by the fixed tokenizer; unverified teacher hypotheses are logged separately in `mastery.json` as `unverified_claims`, never promoted into `demonstrated` without actual evaluation evidence.
- Student training rejects non-positive/missing step, parameter-token or wall budgets. Teacher hypothesis recording requires an explicit wall/experiment budget and fails when exhausted.
- Graph growth/pruning/selective freezing remain disabled in `workspace.json` capabilities and proposal methods; future T2 arms must decide whether to enable them only after separate review.

## T2 experiment integration points

The future T2 harness should instantiate three workspaces from the same initial checkpoint (A fixed curriculum, B static LLM curriculum, C adaptive coding-agent teaching), enforce matched student budgets and separate teacher API costs, freeze each student before independent audit/final evaluation, and write compact result JSON under a committed evidence directory. Existing evaluation code should be invoked by an independent evaluator process, not through teacher-facing methods.
