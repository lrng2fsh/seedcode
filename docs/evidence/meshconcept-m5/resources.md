# Resource Usage and Compute Accounting

All M5 compute is tracked separately from M2/M3/M4 in persistent `ResourceTracker`
state (`resource_usage.json`, `environment.json`) with budget cap 8 GPU-hours; no
external LLM/cloud/paid API used.

## Formal confirmation run

- Device: `cuda` (NVIDIA GeForce GTX 1060, 6 GB); resolved device cuda.
- **Formal M5 GPU-hours: 0.205951** (8-hour cap respected; separate from M4 0.2027 h
  formal + 0.141 h aborted partial, which are not counted as M5 usage).
- Wall time: **741.42 s**; elapsed including overhead: **768.02 s**.
- Estimated training FLOPs: **38,667,445,272**.
- Training steps: **14,412**; training examples: **4,616,706**.
- Peak GPU memory allocated: **18.26 MB**; reserved: **24 MB**.
- Peak CPU RSS: ~1.97 GB.
- Budget controls: max parameters per model 100,000; validation budget 20 queries;
  acquisition budgets 240/200; compositional search cost/time budgets; registry and
  abstraction caps; StageCache fingerprints; persistent resource state for resume.
- Per-stage resource breakdown is in `resource_usage.json` (`stages` array); stage A
  M3/M4 reference work is included in M5 Stage A tracking.

## CPU smoke and separate runs

- CPU smoke (`outputs/meshconcept/m5_smoke`, dedicated low seeds 1M/3M/4M/5M, reduced
  counts): 113.65 s wall, 1,732 steps, 53,870 examples, 98,105,388 FLOPs, 0 GPU-hours;
  decision `SMOKE_ONLY`; archived in `smoke/`.
- CPU demo (`outputs/meshconcept/m5_demo`, development seed 60002005): one acquisition
  cycle, symbolic concept promoted and reused; archived in `demo/`.
- Development screening (CPU, dev seed base 60M) and manual development rehearsals were
  CPU-only and 0 GPU-hours.
- Full test suite: 383 passed in 600.76 s (CPU).

## Isolation/resource audit

`audit_results.json` all checks passed: M5 static agent import audit, runtime worker
process separation, whitelist rejects hidden commands, budget enforced, public keys clean,
M4 isolation preserved, internal/external evidence separation, historical M4 evidence
untouched.
