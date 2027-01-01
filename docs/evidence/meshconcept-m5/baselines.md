# Baselines and Architectural Contribution Evidence

## Formal Stage I baseline matrix (complete; 12 baseline/ablation entries)

| Baseline / arm | Evidence | Result |
|---|---|---|
| M4 discovery without permanent acquisition | Stage I 3 scenarios × 3 downstream tasks | 240 total experiments, success 1.0, **concept_created=false**, rediscovery each task |
| Symbolic caching (fixed symbolic) | Stage C fixed arm | n=10 applicable, success 1.0, mean accuracy 0.999982 |
| Symbolic + compositional abstractions | Stage D abstraction | Accepted in both families; 0.5 planning-step reduction; accuracy preserved |
| Monolithic neural predictor | Stage I (single network per task, 3 cases, 160 steps, hidden 32) | success 0.667, mean accuracy 0.9445 |
| Monolithic continual replay | Stage H replay | 19,500 steps, 5.304M examples, 208.74 s retraining, final accuracy 1.0 |
| Conventional modular neural (fixed neural) | Stage C fixed arm | n=16, success 0.3125, mean accuracy 0.778724 |
| Independent neural mesh (per-concept networks) | Stage I mapping to same independent per-concept neural candidate training | success 0.3125, mean accuracy 0.778724 |
| Hybrid registry (fixed hybrid) | Stage C fixed arm | n=16, success 0.75, mean accuracy 0.837371 |
| MeshConcept without knowledge reuse | M4 rediscovery / scratch | 240 experiments for 3×3 tasks, no persistent concepts |
| MeshConcept without context-aware memory | Stage E unfiltered | incompatible degradation +126.3% mean; success 50%/0% vs scratch 100% |
| MeshConcept without abstraction | Stage D repeated primitives vs abstracted | 2 planning steps vs 1 (0.5 planning-step reduction with abstraction) |
| Complete M5 | Stage C auto + Stage H | automatic success 0.75, mean accuracy 0.871349; lifelong success 1.0; 25 persistent concepts |

## Measurable advantage and honest reporting

- **Cumulative reuse cost advantage:** M4 rediscovery uses 240 new experiments across 3
  scenarios × 3 downstream tasks; complete M5 retrieves persistent concepts with zero new
  acquisition experiments for repeated tasks (measured proxy 0.45; actual cached inference
  latency sub-millisecond to few ms). Gate I measurable advantage true.
- **Retention:** complete M5 existing degradation 0.0, final accuracy 1.0; replay also
  retains 1.0 at 19,500 retraining steps/208.74 s. Reported honestly: replay is a strong
  conventional alternative that matches accuracy on this clean synthetic lifelong suite;
  M5's measured gains are structural/persistent-reuse/auditability and lower retraining
  demand, plus automatic heterogeneous representation selection and context filtering.
- **Symbolic-only truth:** fixed symbolic accuracy 0.999982 (n=10 applicable) exceeds
  automatic overall mean 0.871349 (n=16) because automatic also handles 6 noisy/
  outside-language scenarios where symbolic candidates do not exist. This is reported as
  evidence against claiming neural necessity on in-language tasks; neural/hybrid value is
  limited to noisy/outside-language approximations and did not achieve full mastery on
  outside-language numerical relations in this run.
- **No claimed superiority where absent:** replay accuracy tie and symbolic dominance on
  in-language tasks are explicitly preserved rather than framed as M5 wins.

Artifacts: `baseline_comparison.json`, `representation_comparison.json`,
`context_memory.json`, `compositional_discovery.json`, `lifelong_results.json`,
`confirmation_results.json` Gate I.
