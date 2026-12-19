# Recursive Research Engine (experimental v1)

This phase evolves the **research algorithm** that selects learning-policy
experiments. It builds on the meta-evolution engine: model weights learn;
evolution searches architectures; meta-evolution tests learning policies;
recursive research tests the programs that choose those policy experiments.

It does not establish RSI. It does not autonomously rewrite the repository.

## Run

    seedcode research-init --config configs/research.yaml --workspace outputs/research
    seedcode research-run --config configs/research.yaml --workspace outputs/research
    seedcode research-status --workspace outputs/research

The default is one round, three independent episodes, two policy queries per
strategy, three training seeds per query, three generations and two individuals
per generation. With six catalog actions and shared reference/query results,
the worst case is 378 trained models per round (3 × 3 × 7 × 3 × 2).
The sample configuration is deliberately small; it may yield zero functional
scores and no promotion. A full round is much more expensive than the existing
meta-evolution smoke test. No wall-clock or total disk quota is enforced;
run only on a machine with an appropriate compute/storage budget.

## Scientific memory and curiosity

Each completed round stores hypotheses, source, parent version, unique policy
observations, raw paired trajectories, qualification decisions, work and timing.
Failed trials are archived but excluded from scientific memory. Identical
queries within an episode share physical evidence and are not double-counted
in memory. Evidence is observational, not proof of causal generalization.

The built-in proposer explores under-tested policy families, exploits past
successes and sometimes mutates arithmetic coefficients of the parent program.
A new candidate is evaluated against the active program. Only qualified
programs become the parent of later research rounds. The same frozen prior
memory is available to all arms within a round.

An external LLM can supply a source proposal:

    seedcode research-status --workspace outputs/research --context > research-context.json
    seedcode research-run --config configs/research.yaml --workspace outputs/research --proposals examples/research-strategy.json

The context exposes aggregate observations, not hidden audit seeds, cases,
checkpoint paths or evaluator internals. Do not give the proposer access to
the workspace or host tools if isolation is required.

## Source experiments and trust boundary

A research program is a Python-subset function:

    def score(features):
        return 5 * features[1] + 10 * features[3] - features[0]

The trusted host ranks available, validated policy proposals by the returned
integer. Feature order: historical family attempts, successes, mean gain
times 1000 (unqualified positive gains count as zero), novelty, family index,
episode attempts, episode successes, step, episode best gain times 1000.
Families: functional reward, selection, mutation, crossover, retention, shaping.

Programs are parsed into an allowlisted AST and interpreted, never imported,
compiled to bytecode, passed to exec/eval or run as host Python. Limits are
2048 source characters, 256 AST nodes, 2048 interpreter ticks per scoring call,
64 sequence entries and bounded integers. No filesystem, network, subprocess,
imports, attributes, recursion, or arbitrary calls are available. The judge
receives only integer scores, never executable objects. A rejected program
cannot be promoted. This is language-level isolation, not an OS sandbox for
arbitrary Python; arbitrary core-source replacements remain review-only via
meta-stage-code. The trusted application and local workspace are not protected
from a malicious host user. No self-modification of the judge is allowed.

## Independent judge and matched baselines

Each episode draws fresh training seeds and audit seeds. A fixed learning-policy
reference is trained on the common starting genomes. Every query evaluates a
catalog policy on the same three seeds and independent functional exams using
the existing meta-experiment decide() gates: progress-rate improvement,
retention, final accuracy, per-skill regression and cost. Only a qualified
policy counts as a discovery. The source cannot see audit tasks or seeds.

Four research strategies receive identical query counts and the same catalog,
memory, initial genomes, training limits and audit protocol:

- Active research program (incumbent).
- Proposed research program (challenger).
- Uniform random search without replacement.
- Original fixed research program (least-tested family, seeded ties).

A fixed learning-policy reference provides the zero-discovery comparison.
Identical queries are physically cached but logically charged in full to each
arm, including its share of the reference cost (one full reference per arm).
Actual unique training work is recorded separately. This is query-budget matched
and compute-normalized, not exact FLOP matching: model sizes and token counts
may vary. The challenger cannot use more than 125% of any comparison arm's
parameter-token work in any episode. Parameter-tokens omit evaluation cost;
wall time is recorded for the complete round. Exact FLOP matching is future work.

The research score is the mean area under the best qualified progress-rate gain
curve, divided by the charged research parameter-tokens in billions. The
challenger must improve mean efficiency by more than 5% versus each of the
three search baselines, win at least two-thirds of paired episodes versus each,
avoid mean best-gain and total discovery-count regression, and make at least
one qualified discovery. Zero-score or tied trials never promote.

These are conservative screening rules, not statistical significance. The
examination templates are still limited and reused. Independent new task
families and a final untouched benchmark are necessary before claiming
generalizable recursive improvement. The policy catalog is finite; the system
does not yet invent arbitrary learning algorithms.

## Adoption and rollback

Accepted programs are content-addressed records with parent and decision
metadata. The active pointer is updated only after the judge passes. Rejected
and failed programs leave the active version unchanged. The workspace pins
config, corpus and implementation hashes; use a new workspace after changes.

    seedcode research-rollback --workspace outputs/research --version <version-id>

Use the active research program to select an actual policy proposal for the
existing meta-evolution engine:

    seedcode research-apply --config configs/research.yaml --workspace outputs/research --meta-workspace outputs/research-meta

The meta-engine independently re-tests that policy before adopting it. Research
strategy promotion does not itself alter the active learning policy, and no
Git commits or pushes occur at runtime. Research and meta workspaces must be
separate. Repeated calls can adopt policies if the original meta judge passes.
Research benchmarking currently starts from the pinned base policy, not a
continuously evolving model population. To study a new base policy, use its
configuration in a new research workspace.

## Evidence and next milestones

Regression tests cover the restricted language, query budget, real three-seed
policy evaluation, memory, version integrity, promotion and rollback. CI uploads the real query's paired evidence as the
research-query-evidence artifact. Synthetic
promotion fixtures are tests of logic, not measured research gains. Run full
research rounds and examine actual reports before drawing conclusions.
Next milestones: larger diverse functional exams, independent confirmation
episodes, exact compute accounting, broader bounded operator synthesis, and
longitudinal tests of whether successive accepted research programs actually
discover improvements faster. Arbitrary source-code execution is outside v1.
