# Research adoption roadmap

## Current evidence
Main includes the bounded Recursive Research Engine (PR #3). The first CPU research round ([run 50512171215](https://github.com/lrng2fsh/seedcode/actions/runs/50512171215)) completed in 156 seconds of research time. All four arms (incumbent, challenger, random, fixed) recorded zero qualified discoveries and zero measured research efficiency. The challenger was rejected. The run warned of fewer than three dataset files and contiguous smoke-test splits. This is negative evidence, not a demonstration of RSI.

## Adoption backlog
These are proposed principles, not claims of validated superiority or completed integrations. Review upstream implementation, licenses and reproducibility before reusing code.

| Source | Principle | Deliverable | Status |
|---|---|---|---|
| [OpenRSI](https://github.com/FrontisAI/OpenRSI) | Execution feedback and bounded mutation | Analyze failed and near-miss trials; test feedback-informed proposals against fixed and random search | Partial: offline diagnostics and unit tests committed; integration and validation pending |
| [FunSearch](https://arxiv.org/abs/2312.15065) | Diverse program populations and objective evaluation | Measure candidate diversity, preserve distinct promising candidates, compare against existing search | Pending |
| [AlphaEvolve](https://deepmind.google/discover/blog/alphaevolve-a-gemini-powered-coding-agent-for-designing-advanced-algorithms/) | Evaluator-driven algorithm search | Bounded candidate evaluation and evidence archive; test incremental changes independently | Pending |
| [Sophontic](https://sophontic-open-source.pages.dev/) | Test reasoning claims rather than assume them | Counterfactual exams, causal ablations and matched controls; latent/geometric architecture only as a later experimental challenger | Pending |

## Ordered milestones
- [ ] Confirm CI for research-validation-v2 diagnostics and connect diagnostics to archived evidence.
- [ ] Inspect first-run per-action evidence and identify whether the zero-discovery result reflects insufficient training, task difficulty, or policy search.
- [ ] Build a small licensed, deduplicated coding curriculum with provenance and file-level train/validation/audit separation. Keep audit answers out of training and proposal context.
- [ ] Add counterfactual examinations and controlled ablations with regression tests.
- [ ] Add candidate diversity and feedback-informed search, preserving rejected evidence without treating it as a qualified discovery.
- [ ] Run matched comparisons: original protocol on the improved curriculum, then each new mechanism separately under equal query budgets and recorded compute. Report uncertainty, retention, unseen-task performance and negative results.
- [ ] Run multiple generations only after evidence of learning-policy improvement; assess whether later researchers improve discovery efficiency.
- [ ] Review and merge only after tests pass and limitations are documented.

## Guardrails
Keep the independent judge, restricted interpreter, resource limits, rollback and promotion thresholds unchanged unless a separately reviewed protocol change is justified. Do not expose hidden audit data to candidates. Current compute accounting is a parameter-token proxy, not exact FLOP matching. No unrestricted code execution or automatic core rewrites. Do not claim RSI from CI success, isolated wins or a hypothetical scaling curve.

## Later work
Evaluate external coding benchmarks (EvalPlus first), alternative latent/geometric architectures, and a reviewed deployment feedback queue after the basic learning loop shows measurable gains. Do not buy datasets or scale hardware solely because software tests pass.
