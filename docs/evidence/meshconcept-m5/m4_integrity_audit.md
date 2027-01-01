# Mandatory M4 Integrity Audit (commit `a7f9afd`)

## Finding

Commit `a7f9afd` hardened stochastic-target abstention checks in M4 and was authored
**after** an aborted partial M4 confirmation run had already executed stages on the
frozen M4 confirmation seeds. The original partial run was not archived in the
repository. M4 progress disclosed its ~0.141 GPU-hour cost and qualitative behavior:
11/12 abstention correctness on `confirmation_1` stage F and a stochastic direction
defect on some categorical unidentifiable seeds. The final clean M4 formal run was
executed in a wiped workspace under `a7f9afd` on the same frozen confirmation seeds and
passed all gates (M4 final evidence commit `3465723`).

## Assessment

- **Independence: QUALIFIED, not a fully clean pre-registration.** M4 same-seed
  confirmation is qualified because implementation changed after observing partial
  confirmation behavior. Historical M4 code, protocol, evidence and checkpoints were
  preserved unchanged; no silent revision was made.
- **Historical evidence untouched:** git status for M4/M3 evidence and frozen protocol
  files is clean; M4 protocol SHA-256 remains
  `cc27f1e2df9b7b297fe7501569bf27f19746c7cc717df5222267d8131692bf98`; M3 protocol SHA-256
  remains `b9253035cb8378fba9cb8011cf4b761f7e5861119312abb76b56aa63ff3fed05`.
- **Resolution for M5:** (1) preserve all M4 evidence unchanged; (2) qualify M4 same-seed
  confirmation in M5 documentation; (3) replicate the abstention/no-relation/changing/
  outside-language-sensitive profiles on **fresh untouched seeds** (base `55_000_000`);
  (4) freeze M5 protocol/implementation before audit/confirmation; (5) use fresh disjoint
  M5 seed families — development `60_000_000`, audit `70_000_000`, confirmation
  `(120_000_000, 130_000_000)` — with smoke on dedicated low seeds.

## Fresh untouched-seed replication (Stage A)

8 scenarios on base `55_000_000` (categorical and numerical × outside_language,
unidentifiable, changing, no_relation):

| Environment | Profile | Seed | Status | Abstention/no-relation correct | False validation |
|---|---|---:|---|---|---|
| categorical | outside_language | 55000005 | OUTSIDE_HYPOTHESIS_LANGUAGE | yes | false |
| categorical | unidentifiable | 55002004 | UNIDENTIFIABLE_STOCHASTIC | yes | false |
| categorical | changing | 55004009 | UNIDENTIFIABLE_STOCHASTIC | yes | false |
| categorical | no_relation | 55006020 | NO_RELATIONSHIP | yes | false |
| numerical | outside_language | 55010006 | OUTSIDE_HYPOTHESIS_LANGUAGE | yes | false |
| numerical | unidentifiable | 55012002 | UNIDENTIFIABLE | yes | false |
| numerical | changing | 55014034 | CHANGING_CONDITIONS | yes | false |
| numerical | no_relation | 55016037 | NO_RELATIONSHIP | yes | false |

Result: **8/8 correct, 0 false validations**, `replication_all_correct=true`,
`historical_m4_evidence_untouched_git_status_clean=true`. Full JSON:
`m4_integrity_audit.json`; audit summary: `audit_results.json`. Gate A passed with this
qualified audit and fresh replication.
