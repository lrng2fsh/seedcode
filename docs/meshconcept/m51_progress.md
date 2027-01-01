# M5.1 progress

## Completed

- Recorded clean starting tree, HEAD and historical commit; hashed M2.3, M3, M4 and M5 evidence artifacts, protocols and available M5 checkpoint files in `historical_inventory.json`.
- Reproduced defects A–D before code changes. The weight-copy reproduction showed the returned target checkpoint equal to the source after three recorded target steps.
- Reproduced an original M5 CPU smoke from a detached worktree at `fd2192e`; raw outputs are in `docs/evidence/meshconcept-m51/historical_smoke`.
- Ran a corrected M5 CPU smoke. Gates B, F, I and J changed from pass to fail because required independent evidence is missing; see `before_after_gates.json`. Both smoke runs use reduced protocol counts.
- Traced neural transfer call sites: neither M5 acquisition call passes `related_concept`; preserved evidence has no `related_init_from` marker. The confirmed post-training overwrite is not shown to have run in historical M5 research.
- Corrected transfer order and strict compatibility; introduced pre-event prediction commitments; disabled unsupported external planning and cost pass claims.
- Added CPU regressions and a synthetic independent gate mutation harness. Twenty of twenty tested violations or missing-evidence mutations were rejected. This is test coverage of the harness, not benchmark validity.
- Replaced binary all-success normal intervals with Wilson intervals; dependent-scenario inference remains outstanding.
- Located the repository CUDA environment: `.venv/Scripts/python.exe`, PyTorch 2.7.1+cu118, GTX 1060 6 GB. The system Python uses CPU-only PyTorch.

## Outstanding

- Full independent evaluator isolation, leakage canaries and adversarial benchmark expansion.
- Independent false-concept promotion evaluation and real-observation rollback.
- Executable environmental planning interface and negative controls.
- Matched transfer arms, eleven fair architectural baselines and comparable resource accounting.
- M2.3, M3 and M4 reproduction beyond the targeted source review.
- Corrected formal freeze, untouched confirmation seeds and statistical inference.

These are substantive scientific gaps. Historical PASS flags do not fill them.
