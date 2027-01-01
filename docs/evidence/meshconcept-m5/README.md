# MeshConcept M5 Evidence Archive

**Formal decision:** **PROCEED** — all pre-registered Gates A–J satisfied under frozen
protocol `meshconcept-m5-v1` (SHA-256
`2fb27b69856b1a813b9281875854e2107c44fc9ddab20fd72c247f576f348802`).
**Formal run:** CPU/GPU device `cuda`, NVIDIA GeForce GTX 1060, clean git commit
`fd2192e7435cf63e41204739d1d65b51c78becd7` on branch `research/meshconcept`,
`git_dirty=false`. **Formal M5 compute:** `0.205951` GPU-hours (wall 741.42 s, elapsed
including overhead 768.02 s), tracked separately from M2/M3/M4; budget cap 8 GPU-hours.
**Full test suite:** 383 passed in 600.76 s (369 pre-existing M2.1–M4 tests + 14 new M5
tests).

## Index

| Required evidence | File(s) |
|---|---|
| Architecture diagrams | `architecture.md` |
| M4 integrity audit | `m4_integrity_audit.md`, `m4_integrity_audit.json` |
| Representation/Factory specs | `representation_factory.md`, `representation_comparison.json` |
| Neural vs symbolic/hybrid | `neural_symbolic_hybrid.md` |
| Autonomous acquisition | `autonomous_acquisition.md`, `acquisition_results.json`, `results.csv` |
| Compositional discovery | `compositional_discovery.md`, `compositional_discovery.json` |
| Abstraction | `abstraction.md`, `abstraction_results.json` |
| Context memory | `context_memory.md`, `context_memory.json` |
| Promotion/rollback | `promotion_rollback.md`, `promotion_rollback.json` |
| Routing integration | `routing_integration.md`, `routing_integration.json` |
| Lifelong learning | `lifelong.md`, `lifelong_results.json` |
| World model | `world_model.md`, `world_model_integration.json` |
| Baselines | `baselines.md`, `baseline_comparison.json` |
| Learning curves / compute-to-mastery | `learning_curves_compute_to_mastery.md`, `learning_curves.json`, `compute_to_mastery.json` |
| Registry growth | `registry_growth.md`, `registry_growth.json` |
| Statistical analysis | `statistical_analysis.md`, `statistical_analysis.json` |
| Failed experiments | `failed_experiments.md`, `failed_experiments.json` |
| Resources | `resources.md`, `resource_usage.json`, `environment.json` |
| Frozen protocol | `frozen_protocol.md`, `protocol.json` |
| Dataset/environment manifests | `dataset_environment_manifests.md`, `dataset_manifest.json`, `environment.json` |
| Commits | `commit_hashes.md` |
| Reproduction | `reproduction.md`, `demo/`, `smoke/` |
| Decision | `final_decision.md`, `report.md`, `confirmation_results.json` |
| Complete acquisition traces (≥10) | `traces.md`, `traces/trace_*.json`, `acquisition_traces.json` |
| Raw per-split stage artifacts | `raw_stages/`, `plots/` |

The full formal run report is `report.md`; all structured metrics are in the JSON files
copied verbatim from the formal output directory. `raw_stages/` preserves per-split
stage outputs (both independent confirmation seed families) whereas some combined JSON
artifacts take top-level summaries from the first split; the gate evaluator in
`confirmation_results.json` aggregates both splits.
