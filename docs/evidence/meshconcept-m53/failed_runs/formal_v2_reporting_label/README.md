# Preserved M5.3 formal v2 run — confirmation report label defect

This directory preserves the second formal CUDA run (freeze commit `fbd6919`, freeze
manifest SHA-256 `832b9896…`, confirmation seeds `969547017, 1132222694, 874419013,
1146559417, 839851332`).

The v2 gate results, raw evidence, top-level summary/report and standalone reviewer scorer
were internally consistent (decision PIVOT; Gates A/B/C/D/F/G/H/I/K pass, E and J fail).
However, the frozen confirmation report labelled itself "Decision source: UNKNOWN" and
"Gate table scope: development evidence" because `decision_source` was omitted from
`confirmation_results.json`. This was a reporting-label defect only; no gate, raw
prediction, artifact hash or decision changed.

Per the pre-registered protocol, v2 was preserved, the label was fixed in commit `aa93dd0`,
a new freeze (v3, `freeze_manifest.json` at the evidence root) was built, and fresh
confirmation seeds were generated excluding all prior seeds. The full v2 output working
tree remains at `outputs/meshconcept/m53_formal_v2_reporting_label/`.

Files here are copied from the preserved v2 run; v2 manifests are also retained as
`freeze_manifest_v2.json` and `confirmation_seed_manifest_v2.json` at the evidence root.
