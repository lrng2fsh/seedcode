# Adaptive neural graph — M4.2 specification: fixed-architecture learnability and scaling

Date: 2026-12-30
Status: specification and staged investigation plan; no new learning architecture or graph growth is introduced. Preserve all existing frozen M4/M4.1 evidence and negative results.

## Objective
Determine whether the existing fixed TinyCodeModel architecture can learn the existing M4.1 synthetic tasks at all, diagnose mechanical/optimization failures, measure memorization and held-out generalization separately, and scale capacity only where evidence justifies it. All experiments use the existing M4.1 task generators, answer-masked tokenization, curriculum/checkpoint/evaluation components and fixed transformer architecture.

## Resource limits and stop conditions
- Hardware: existing CUDA-enabled PyTorch on GTX 1060 6 GB; no driver/torch changes.
- Phase/run limits: diagnostics ≤ 300 s; memorization stage ≤ 1,800 s total; 117K extended training ≤ 3,600 s total; capacity scaling ≤ 5,400 s total; confirmation ≤ 1,800 s total. Max 5M parameters, ≤ 4096 MB GPU/process working set target, ≤ 1024 MB workspace disk, finite loss/gradients required.
- Stop and report for review if any initial mechanical diagnostic fails, if the model cannot memorize one example within the explicit stage step cap, or if memorization does not progress from 1 → 10 → 100 examples. Do not increase capacity unless the 117K fixed model demonstrates meaningful learnability on simple pattern/sequence tasks.

## Stage 0 — mechanical diagnostics
Using existing M4.1 task generation/encoding/evaluation:
1. Single-example/10-example/100-example memorization is tested separately from held-out accuracy.
2. Verify answer-only labels mask prompt/pad tokens and align answer targets exactly.
3. Verify causal prefix logits match full-sequence logits on the prefix (dropout disabled).
4. Verify training-only tokenizer round-trip and no unknown tokens in prompts/answers; included newline terminator is supervised.
5. Verify gradient flow to embeddings/blocks/final norm/head (non-None, finite, nonzero where expected).
6. Verify deterministic greedy decoding on a controlled oracle model returns the expected answer and exact-match evaluation scores 1.0.
7. Implement and verify deterministic rule-based solvers for all five M4.1 families/difficulties as task-correctness/learnability references; solvers must solve 100% of generated train/development/audit/final tasks without looking at stored answer labels.

## Stage 1 — memorization ladder
Run fixed ~117K TinyCodeModel on deterministic subsets from existing pattern/sequence generators:
- 1 example, then 10 examples, then 100 examples.
- Same answer-only masked objective/AdamW fixed architecture; train until training-set exact-match accuracy reaches 100% or explicit step cap (configurable, e.g., 500/1,500/3,000 steps). Record steps to memorize, training curves, train-vs-held-out accuracy, GPU memory/time, failures. Stop if one example fails or 1→10→100 progression fails.

## Stage 2 — extended training of the smallest fixed model
Fixed ~117K model on pattern_recognition + sequence_prediction training examples (starting difficulty 1–2; arithmetic/rule/composition deferred until these are learnable). Train one reproducible run with checkpoints/evaluations at 300, 1,000, 3,000 and 10,000 optimizer steps (or staged evaluations, explicit step cap). Record:
- training-set functional exact-match accuracy and held-out development functional accuracy separately;
- validation/training loss, gradient norms, failure categories and representative predictions;
- GPU memory/time/cost; learning curves.
Advance to capacity scaling only if meaningful functional learning on pattern/sequence is demonstrated.

## Stage 3 — fixed-capacity scaling (conditional)
If Stage 2 shows learnability, compare fixed TinyCodeModel capacities approximately 117K, 500K, 2M and 5M parameters (config-selected to stay under 5M cap) at the development-selected training budget on the same pattern/sequence splits. Record train/dev functional accuracy, loss, costs, memory and failure patterns; no graph growth or new mechanisms. If Stage 2 does not justify scaling, record that justification failure instead of spending the budget.

## Stage 4 — development pilots and frozen confirmation protocol
Use only development data for configuration selection. Freeze a separate confirmation protocol JSON with fresh independent corpus/development/audit/final seeds (generated before any confirmation evaluation), selected configuration/steps, hashes and resource limits. Train the selected fixed model under that frozen protocol; evaluate fresh independent audit and final datasets after training freeze; report train/dev/audit/final functional accuracy, retention (undefined when reference solved zero), generalization gaps, costs and representative failures. Never tune on confirmation audit/final data.

## Deliverables and reporting
- `docs/adaptive-neural-graph-m4.2-progress.md` with exact commands, environment, stage outcomes, stop reasons, test/smoke evidence, resource usage and limitations.
- Compact machine-readable JSON results in `docs/evidence/adaptive-neural-graph-m4.2/` (diagnostics, memorization ladder, extended-training curves, capacity results if run, frozen confirmation protocol and results). Do not commit model checkpoints.
- Preserve all negative results and existing M4/M4.1 frozen evidence. No U1–U4, M5 or main merge.
