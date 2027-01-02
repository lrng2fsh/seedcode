# Preserved M5.3 formal v1 run — post-confirmation reporting defect

This directory preserves the first formal CUDA run (freeze commit `7073d0c`, freeze
manifest SHA-256 `7a5fab6f…`, confirmation seeds `781007228, 748252041, 1042132616,
1035101434, 1095030742`). Its underlying evaluator results, raw evidence and standalone
scorer were consistent, but the top-level summary/report generation had a post-confirmation
reporting defect:

- `audit_summary.json` and `final_decision.json` carried the development gate status and
  development `decision_rule` (`conventional_baseline_symbolic_first_fallback…`) while the
  `decision` and reasons came from post-freeze confirmation.
- The top-level `report.md` displayed the development gate table while printing the
  confirmation decision and reasons; the confirmation report's stage-outcomes section was
  empty.

The defect did not change any evaluator gate, raw prediction, artifact hash or the
standalone scorer's decision (the confirmation result was STOP). Per the pre-registered
protocol, the defective run was preserved, the reporting code was fixed in commit
`fbd6919`, a new freeze (`freeze_manifest.json` at repository evidence root) was built, and
fresh confirmation seeds were generated and excluded the v1 seeds. The full v1 output
working tree remains at `outputs/meshconcept/m53_formal_v1_reporting_defect/`.

Files here are copied from the preserved v1 run; the v1 manifests are also retained as
`freeze_manifest_v1.json` and `confirmation_seed_manifest_v1.json` at the evidence root.
