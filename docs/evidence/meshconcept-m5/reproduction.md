# Reproduction

## Environment

Python 3.12.0, torch CUDA available (NVIDIA GeForce GTX 1060), NumPy 2.5.5, psutil 7.2.2,
Windows 10. No external LLM/cloud/paid API; no scipy/sklearn dependency.

## Commands

```powershell
# Frozen protocol smoke (CPU, dedicated low seed family, reduced counts, SMOKE_ONLY)
.venv\Scripts\seedcode.exe mesh research-m5 --device cpu --smoke --output outputs\meshconcept\m5_smoke

# Development screening only (dev seed family 60M, CPU)
.venv\Scripts\seedcode.exe mesh research-m5 --device cpu --stage development --output outputs\meshconcept\m5_dev --protocol configs\meshconcept\m5_protocol_v1.json

# Formal confirmation (fresh output dir; CUDA; <=8 GPU-hours; all stages)
.venv\Scripts\seedcode.exe mesh research-m5 --device cuda --max-hours 8 --stage all --output outputs\meshconcept\m5 --protocol configs\meshconcept\m5_protocol_v1.json

# Individual stages / audit / resume examples
.venv\Scripts\seedcode.exe mesh research-m5 --device cpu --stage audit --output outputs\meshconcept\m5_audit --protocol configs\meshconcept\m5_protocol_v1.json
.venv\Scripts\seedcode.exe mesh research-m5 --device cpu --stage stage_e --output outputs\meshconcept\m5_stage_e --protocol configs\meshconcept\m5_protocol_v1.json
.venv\Scripts\seedcode.exe mesh research-m5 --device cuda --max-hours 8 --stage all --output outputs\meshconcept\m5 --protocol configs\meshconcept\m5_protocol_v1.json

# Reproducible CLI autonomous acquisition demonstration (development seed only)
.venv\Scripts\seedcode.exe mesh research-m5 --device cpu --demo --output outputs\meshconcept\m5_demo --protocol configs\meshconcept\m5_protocol_v1.json

# Full regression tests (383 tests)
.venv\Scripts\python.exe -m pytest tests -q
```

## Run observations

- Formal run loaded frozen protocol `2fb27b69…4802`, completed all stages/resume-cacheable
  artifacts, decision `PROCEED`, all Gates A–J true, `formal_protocol_run=true`.
- Rerunning the same formal command reuses valid `StageCache` stage artifacts unless
  `--force`; persistent `ResourceTracker` state resumes; tests cover resume/cache,
  deterministic replay, lazy loading, budgets and tamper rejection.
- CLI demo output: existing concepts 0 → unknown categorical relationship (development
  seed 60002005) → candidates SYMBOLIC/NEURAL/HYBRID → selected SYMBOLIC → independent
  validation accuracy 1.0 → concept registered → downstream task REUSED → final count 1,
  existing artifacts unchanged, degradation 0.0. Archived in `demo/demo_result.json` and
  `demo/demo_cli_output.txt`.
- Smoke CLI: 12 traces, all paths exercised, protocol SHA smoke-specific
  `dd1a263d…d83d`, decision `SMOKE_ONLY`; Gate A/H false only because smoke reduces M3
  reference steps and lifelong count below the formal 25 requirement; archived in
  `smoke/smoke_report.md`, `smoke/smoke_confirmation_results.json`,
  `smoke/smoke_resource_usage.json`, `smoke/smoke_cli_output.txt`.
- Full tests: 383 passed in 600.76 s (369 M2.1–M4 pre-existing + 14 new M5 tests).
