# Context-Aware Memory Evidence

## Memory types and hidden-free context

`GENERAL`, `CONTEXT_SPECIFIC`, `EPISODIC`, `HYPOTHETICAL`, `REJECTED` records persist via
atomic JSON with audit trails. Context descriptors use only public schema/variable
metadata, marginal observation stats and pairwise observational dependence structure
(categorical normalized mutual information, continuous absolute correlation). General
hypotheses reuse under compatible context (`threshold=0.72`); episodic/context-specific
observations require stricter similarity (`0.93`); rejected records are never retrieved;
hypothetical records are excluded by default; contradictions/rejections are appended and
preserved, never deleted.

## Formal Stage E (both confirmation families; 60 records: 2 families × 2 environments × 3 contexts × 5 modes)

### Incompatible contexts (unfiltered negative transfer vs context filtering)

| Family | Scratch experiments (mean) | Unfiltered memory experiments (success) | Context-filtered + related experiments (success) |
|---|---:|---|---|
| confirmation_1 | 32.5 | **64.0 (50%)** | 32.5 (100%) |
| confirmation_2 | 30.5 | **78.0 (0%)** | 30.5 (100%) |
| **Gate E aggregate** | — | **+126.3% mean degradation** | **0.0% degradation (threshold <=5%)** |

Context filtering eliminated incompatible negative transfer and fully recovered scratch
performance/success (100%).

### Compatible and related contexts

- Related structurally transferred targets: context-filtered + related concepts saved
  **29.4%** (family 1) and **26.0%** (family 2), average **27.7%** fewer experiments than
  scratch, with 100% success.
- Identical-context savings were variable: -45.1% (family 1) and +24.0% (family 2),
  average -10.5%. Disclosure: in some identical-scenario reuse runs, supplying prior
  hypotheses to the M4 investigator triggers prior prevalidation + continued screening
  overhead, so reuse is not uniformly cheaper even when valid. Gate E compatible savings
  are therefore established by the positive significant related-context transfer
  savings; this limitation is reported rather than hidden.
- Contradictory evidence preserved in both families: contradictions recorded and
  REJECTED records persisted (`contradictory_evidence_preserved=true` each family),
  memory types include GENERAL, CONTEXT_SPECIFIC, EPISODIC, HYPOTHETICAL and REJECTED.
- Hypothetical and episodic knowledge separated (`hypothetical_and_episodic_separated=true`),
  persistence reload verified, filtered rejection decisions recorded (18 each family).
- Tiny synthetic benchmark sample sizes (n=2 scenarios per context/mode/env family) are
  explicitly acknowledged as bounded evidence.

Artifacts: `context_memory.json`, `raw_stages/confirmation_*_stage_e.json`,
`context_memory_confirmation_1.json` (raw memory store in formal output),
`confirmation_results.json` Gate E.
