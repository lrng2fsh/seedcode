# Meta-evolution: evolve the learning process

SeedCode now has an opt-in outer loop. The inner loop evolves models. The outer
loop proposes a change to the inner loop, runs paired multi-generation trials,
and retains a policy only when it accelerates measured functional progress.

## Run

    seedcode meta-run --config configs/meta.yaml --workspace outputs/meta --rounds 1
    seedcode meta-status --workspace outputs/meta

The default proposer is a bounded heuristic, not a trained LLM. It explores
selection, mutation rate, per-trait mutation multipliers, crossover bias, elite
count, fitness weights and nonlinear score shaping. Each subsequent round starts from the active winner.
The sample run trains 72 candidates (2 arms × 3 seeds × 3 generations × 4
individuals), plus checkpoint examinations. This can take time; there is no
hard wall-clock timeout. Start with one round. No GPU is required.

To use your own model or meta-agent (initialize without training if needed):

    seedcode meta-init --config configs/meta.yaml --workspace outputs/meta
    seedcode meta-status --workspace outputs/meta --context > meta-context.json

Give that context to your model and ask it to return a single JSON proposal
using the supplied schema. Do not provide the trial directory or private audit
seeds to the proposer. Then run:

    seedcode meta-run --config configs/meta.yaml --workspace outputs/meta --proposals examples/meta-policy.json

The Python API run_meta(..., proposer=callback) also accepts a trusted host
callback that takes the aggregate context and returns a proposal dict. Model
outputs are validated as data, never executed. The callback itself is trusted
application code. No provider credentials or external API are required.

A proposal can change only the allowlisted operator and fitness parameters.
Mutation multipliers replace the entire multiplier map if supplied; omitted
traits retain the original default probability. Crossover bias is the
probability of taking a trait from parent B. Fitness score_powers can change
individual reward/penalty terms from linear to bounded power curves (0.25–4);
for example {"functional": 0.5} uses a square-root reward. The exam, data, compute limits,
promotion criteria and outer controller are not proposal targets.

## How the outer loop measures progress

For each of three distinct training seeds, generate a common starting
population and run the incumbent and challenger for at least three generations.
Select one champion per generation by fixed development functional score, then
validation loss (not the candidate's mutable fitness). Examine each champion
on a fresh, paired audit suite after training; no audit result influences the
inner loop. These suites are outer-loop validation, not a final independent test.

The primary score is average post-start pass@1 gain divided by total post-start
parameter-tokens (billions). Parameter-tokens are a rough training-compute
proxy, not measured FLOPs. Count every trained candidate, reject incomplete
runs, and record training tokens and total wall time. The population and
generation counts and maximum per-model steps are fixed; actual work may differ.
A candidate must:

- Have positive mean progress rate and improve the incumbent's mean rate by
  more than 5% of its absolute rate (and a tiny numerical floor).
- Win on at least two-thirds of paired seeds.
- Have identical initial audit task successes and compute proxy.
- Avoid final accuracy regression on every seed, >10-point skill regression,
  and >10% loss of incumbent final passed tasks when there are any.
- Use at most 125% of incumbent parameter-token cost on every seed.

All-zero functional scores do not justify promotion. These are provisional,
conservative screening rules, not statistical significance. Fresh cases
reduce direct overfitting, but task templates repeat. A separate, untouched
benchmark with new task families and compute-matched trials is still needed.

## Versioning and rollback

Each workspace pins the base config, corpus content and SeedCode Python source
hashes. Use a new workspace if any changes. Each round archives its proposal,
paired trajectories, decision, and checkpoint artifacts. Failed or rejected
trials leave the incumbent active. Promoted versions get immutable-by-convention
configuration snapshots in versions/<id>/config.yaml and a parent pointer.
The active.json file identifies the current winner. Use that configuration for
normal evolution:

    seedcode evolve --config outputs/meta/versions/<id>/config.yaml --output outputs/winner

To restore a prior accepted version:

    seedcode meta-rollback --workspace outputs/meta --version <id>

The workspace has a single-writer lock. If a process crashes, inspect it before
manually clearing a stale lock. No source changes or Git pushes occur during
meta-run. Keep the workspace private if you want the audit seeds hidden.

## Source-code proposals (review-only)

A model may propose complete replacement text for mutation.py, crossover.py,
selection.py or fitness.py. The JSON format is:

    {
      "kind": "code",
      "hypothesis": "Explain the intended improvement",
      "files": [{
        "path": "seedcode/evolution/mutation.py",
        "base_sha256": "<sha256 of the current file bytes>",
        "replacement": "<complete proposed Python source>"
      }]
    }

    seedcode meta-stage-code --repo . --workspace outputs/meta --proposal code-proposal.json

The command checks paths, sizes and original file hashes and archives the
proposal as inert JSON. It does not apply, import, compile or execute the code.
A human must review and test it in a separate isolated checkout. A changed
implementation requires a new workspace. Automatic arbitrary-source
experimentation and promotion are deliberately not enabled: generated Python
could modify the evaluator, forge results or access the host. A separate
credential-free, resource-limited runner and external immutable judge are
required before enabling that capability.

## Limits

Meta v1 supports sequential plain-transformer experiments only. It does not
resume an existing model population across outer rounds; it repeats matched
experiments from common initial genomes. It retains the winning learning
policy, not the best model weights as a universal starting checkpoint. No
claim of recursive self-improvement is justified until actual paired trials
show repeatable improvements on independent benchmarks.
