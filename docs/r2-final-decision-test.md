# R2 — Final SeedCode continuation decision test
Status: authorized specification only; implementation and execution pending. Preserve all previous negative evidence. No main merge.

## Question
Does a cost-aware retention policy improve lifetime cost per independently verified successful task relative to a credible existing continual-learning agent using its normal memory policy? This is a practical continuation gate, not an AGI or novelty test.

## Hard limits
Four hours total development and execution effort; USD 10 total incremental API charges across reproduction, pilot and any correction/confirmation. No GPU training, hardware purchases, new synthesis engine or architecture. Track actual usage including coding-agent costs where measurable; disclose subscription usage separately. If provider costs cannot be bounded, do not call it. Reserve at least $3 and one hour for a possible confirmation. Stop on any limit. Do not silently switch models or enlarge budgets.

## Stage 0: feasibility and reproduction
Inspect https://github.com/cxcscmu/SkillLearnBench and its paper https://arxiv.org/abs/2604.20087; also investigate AgentCL (https://arxiv.org/abs/2606.02461) if the first is unsuitable. Verify actual repository, license, runnable tasks, dependencies, evaluator, model compatibility and prices. Pin commit and model version. Choose one existing runnable agent with persistent skill retrieval and independent executable verification. Reproduce a small upstream example using its documented configuration or explicitly label a changed-model smoke test as such. Record expected and observed behavior. If no credible baseline is runnable within budget, report BLOCKED and recommend suspension; do not substitute a homemade toy benchmark. Do not claim reproduction of published aggregate scores from a smoke test.

## Stage 1: paired pilot
Freeze protocol JSON before scored execution, including selected task IDs, order, split hashes, model, temperature, seeds where supported, prices, policy constants and budget. Use three task streams: related reusable workflows, unrelated tasks, and changed requirements where old skills can interfere. Select at least 12 scored held-out tasks total (at least 4 per stream), plus disjoint acquisition tasks, from existing benchmark if available; any adaptation must retain independent executable verification and be disclosed. If unavailable within budget, stop. Prefer three chronological learning rounds. No test labels, verifier internals or task-family routing hints in agent context. No exact duplicate prompts/instances across acquisition and evaluation. Both arms see same permitted feedback and same chronological task stream, independent memory stores and identical initial state, tools, model, inference limits and retry policy. Reset environment between paired tasks. Alternate execution order to reduce provider effects. No manual intervention or tuning on scored tasks.

A: upstream agent's ordinary persistent skill retrieval and retention, unchanged.
B: same agent with minimal cost-aware retention/routing policy. No other differences. Use observed acquisition/verification cost, successful reuse savings, retrieval overhead, failures and age. Predefine a simple deterministic rule (e.g. probation for new verified skills, promote when estimated future savings exceed remaining acquisition/maintenance cost; quarantine after verified failures; retain rollback). Fix horizon and priors before scoring. Do not use counterfactual baseline results from held-out tasks to drive B. Count policy overhead. Use existing memory API; if invasive changes required stop.
Optional no-memory reference only if budget permits, never replace A.

## Accounting and integrity
For each task log arm, ID, round, success from independent verifier, input/output/cached tokens, actual billed USD or documented price estimate, model calls, wall time, tool calls, retrieval/maintenance/verification costs, failed attempts, memory size and skill usage. Charge all acquisition, retries, rejected skills, policy overhead and evaluation costs attributable to each arm; report shared reproduction costs separately and overall total. Separate local compute/time from USD, do not invent conversion. Use provider usage metadata, disclose missing values; no pass if material cost data missing. No secrets in logs. Hard cap via projected maximum request cost plus actual cumulative cost; stop before overspend. Sandbox generated code and deny access to held-out answers and evaluator internals.

Primary metric = total arm lifecycle USD / number of independently verified successful scored tasks (zero successes => infinity). Report raw cost, success counts, paired accuracy difference, cost per success, tokens, wall, per-stream and per-round results, and break-even if observed. Savings = 1 - B cost per success / A cost per success. Include all failed tasks and acquisition cost. No cherry-picking. Accuracy gate: B loses no more than 2 percentage points overall versus A and no net success loss in changed-requirements stream. With small samples this is a screening gate, not statistical noninferiority. Report paired outcomes and uncertainty; no novelty claim.

## Decision
- >=25% savings and accuracy gate: promising; freeze policy and recommend independent confirmation on fresh tasks, no automatic expansion.
- >=10% and <25% savings with accuracy gate: at most one cheap confirmation within remaining original budget, otherwise suspend pending review.
- <10% savings, accuracy gate failure, or material deterioration with accumulated knowledge: recommend suspend/archive.
- Existing baseline already provides equivalent benefit: reuse upstream rather than develop SeedCode.
- Invalid methodology: at most one correction within original limits, preserve failed run; otherwise BLOCKED/suspend.
- Budget exhaustion or insufficient valid paired tasks: inconclusive, not a positive or negative scientific result; recommend suspension pending review.
No threshold changes after results. No C3 or new pivot.

## Deliverables
Commit minimal adapter/harness, focused integrity/accounting tests (including zero-success, budget stop, leakage, paired IDs), exact commands, pinned dependency versions, frozen protocol, redacted per-task JSONL, aggregate JSON and findings.md under docs/evidence/r2-final-decision/. Include upstream links/license, actual spend/time, limitations and explicit recommendation. Report actual tests run. Push research branch and stop for independent review. Do not merge main or delete historical work.
