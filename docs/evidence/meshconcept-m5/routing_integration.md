# Routing Integration Evidence

## Automatic descriptors without manual mapping

`UnifiedRouter` builds descriptors automatically from concept schema, variable roles,
capability tags, canonical behavior probes and deterministic hashed embedding; no manual
task-to-concept mapping is used (`manual_task_mapping_used=false`). Queries carry public
behavioral example observations to disambiguate concepts sharing variable names across
contexts/representations. Applicability/context checks, duplicate descriptor handling,
quarantined exclusion, M3 router bridge consumption and integration cost accounting are
automatic.

## Formal Stage G (both confirmation families)

| Metric | confirmation_1 | confirmation_2 | Gate G |
|---|---:|---:|---:|
| New-concept routing success | **1.00** | **1.00** | >=0.90 PASS |
| Existing concept routing degradation | **0.00** | **0.00** | <=0.02 PASS |
| Existing artifact/checkpoint hashes unchanged | true | true | required PASS |
| Quarantined concept excluded from routing | true | true | PASS |
| Mixed symbolic/hybrid registry acquired | HYBRID + SYMBOLIC | HYBRID + SYMBOLIC | reported |
| Non-symbolic concepts retrieved | 1 | 1 | — |
| Route calls / mean route latency | 52 / 1.287 ms | 52 / 0.804 ms | reported |
| Descriptor/index registration cost | 0.0131 s | 0.0141 s | reported |

- New concepts included categorical atomic/switch, numerical linear/threshold_relu/
  linear_noisy (hybrid), and existing routing degradation was measured on held-out
  validation rows with behavioral examples.
- M3 bridge consumes newly acquired concepts through the unified descriptor router.
- Integration cost (descriptor build, embedding, index update, registration, routing)
  reported despite no router retraining.
- Ambiguous schema-only queries are explicitly flagged rather than silently mapped.

Artifacts: `routing_integration.json`, `raw_stages/confirmation_*_stage_g.json`,
`confirmation_results.json` Gate G.
