# MeshConcept M5 — Autonomous Concept Creation and Dynamic Knowledge Expansion

- Protocol: `meshconcept-m5-smoke` SHA-256 `dd1a263dabc10b304a15992b25ba77376deb84464dd3164b31647f4ff9d6d83d`
- Formal protocol-compliant run: **no**
- Seeds: [42, 43, 44, 45, 46]; confirmation bases: [4000000, 5000000]
- Device: `cpu`; git commit `fd2192e7435cf63e41204739d1d65b51c78becd7`
- M2.1-M4 implementations, protocols, evidence and frozen checkpoints preserved unchanged; M5 compute tracked separately (8 GPU-hour cap).

## 1. Final research decision

### **SMOKE_ONLY**

- CPU smoke mode with minimal compute exercises paths only and is not a research result.
- Meaningful progress exists but essential gates remain insufficient.
- Failed gates: gate_a_reference_integrity, gate_h_lifelong_acquisition

## 2. Gate summary

| Gate | Satisfied | Key evidence |
|---|---|---|
| gate_a_reference_integrity | no | `{"m3_reproduction_accuracy": 0.01, "m4_relation_discovery_functional": false, "checkpoint_integrity": true, "isolation_and_leakage": true, "m4_integrity_audit": true, "historical_protocol_fingerprints": true, "memory_persistent": true}` |
| gate_b_autonomous_acquisition | yes | `{"categorical_complete_acquisition": 1.0, "numerical_complete_acquisition": 1.0, "downstream_reuse_success": 1.0, "no_human_supplied_identity_or_representation": true}` |
| gate_c_representation_reliability | yes | `{"automatic_within_two_percentage_points_of_best_fixed": 0.0, "symbolic_neural_hybrid_constructed": ["hybrid", "neural", "symbolic"], "resource_cost_and_complexity_reported": true, "no_forced_neural_when_unsupported": true}` |
| gate_d_compositional_discovery | yes | `{"novel_composition_success": 1.0, "reusable_abstractions_demonstrated": true, "heldout_validation": true, "search_cost_and_out_of_language_reported": {"search_cost_total": 312, "out_of_language_symbolic_failures": 1}}` |
| gate_e_context_memory | yes | `{"incompatible_negative_transfer_reduced_vs_unfiltered": {"unfiltered_degradation": 0.8541666666666666, "filtered_degradation": 0.0}, "incompatible_degradation_vs_scratch": 0.0, "compatible_savings": {"identical_savings": 0.36363636363636365, "related_filtered_savings": 0.2727272727272727}, "contradictory_evidence_preserved": true}` |
| gate_f_safe_promotion | yes | `{"false_promotion_rate": 0.0, "unnecessary_creation_rate": 0.0, "correct_abstention_unidentifiable": true, "quarantine_and_rollback": true}` |
| gate_g_routing_integration | yes | `{"new_concept_routing_success": 1.0, "existing_routing_degradation": 0.0, "checkpoints_unchanged": true, "total_integration_cost_reported": true}` |
| gate_h_lifelong_acquisition | no | `{"min_opportunities": 2, "acquisition_success": 1.0, "existing_degradation": 0.0, "mixed_downstream_success": 1.0, "registry_growth_and_duplication_reported": {"registry_growth": 2, "duplicate_creation_count": 0}}` |
| gate_i_architectural_contribution | yes | `{"measurable_advantage": {"cumulative_cost_advantage": true, "retention_comparison": {"complete_existing_degradation": 0.0, "replay_final_accuracy": 1.0, "complete_final_accuracy": 0.9999999999999998}}, "strong_conventional_alternatives_compared": ["stage", "split", "fixed_representation_arms", "m4_discovery_without_acquisition", "monolithic_neural_predictor", "complete_m5", "replay_monolithic", "baseline_matrix", "ablation_arms", "architectural_contribution", "stage_wall_seconds"], "symbolic_on` |
| gate_j_world_model | yes | `{"pre_acquisition_unknown": [true], "post_acquisition_multi_step_correct": [true], "external_transition_predictions_verified": [true], "counterfactual_correct": [true], "planning_success": [true], "unknown_and_uncertainty_handling": [true], "internal_never_independent_evidence": [true]}` |

## 3. Stage summaries

### stage_a

```json
{
  "stage": "stage_a_reference_integrity",
  "m3_protocol_sha256": "b9253035cb8378fba9cb8011cf4b761f7e5861119312abb76b56aa63ff3fed05",
  "m4_protocol_sha256": "cc27f1e2df9b7b297fe7501569bf27f19746c7cc717df5222267d8131692bf98",
  "historical_protocol_fingerprints_preserved": true,
  "m4_reproduction": {
    "m3_reproduction_accuracy": 0.01,
    "checkpoint_integrity_unchanged": true,
    "m4_relation_discovery_functional": false,
    "m4_stage_a_gate_checks": {
      "m3_reproduction_accuracy": false,
      "m3_frozen_protocol_preserved": true,
      "checkpoint_integrity": true,
      "isolation_and_leakage_audit": true
    }
  },
  "isolation_audit": {
    "schema_version": "meshconcept-m5-isolation-audit-v1",
    "checks": {
      "m5_static_agent_imports": true,
      "ground_truth_command_rejected": true,
      "hidden_command_rejected": true,
      "invalid_request_generic": true,
      "public_schema_no_hidden_keys": true,
      "initial_observations_public_only": true,
      "client_budget_enforced": true,
      "client_whitelist_rejects_ground_truth": true,
      "client_no_hidden_spec_attr": true,
      "public_state_no_hidden_keys": true,
      "worker_process_separate": true,
      "m4_isolation_audit_preserved_pass": true
    },
    "all_checks_passed": true,
    "static_import_audit": {
      "agent_modules": [
        "concept_interface.py",
        "symbolic_concept.py",
        "neural_concept.py",
        "hybrid_concept.py",
        "compositional_concept.py",
        "representation_selector.py",
        "hypothesis_expansion.py",
        "abstraction.py",
        "context_memory.py",
        "candidate_training.py",
        "validation.py",
        "promotion.py",
        "rollback.py",
        "registry_integration.py",
        "routing_integration.py",
        "concept_factory.py",
        "acquisition_loop.py",
        "lifelong_learning.py",
        "world_model.py",
        "environment_client.py"
      ],
      "module_imports": {
        "concept_interface.py": {
          "imports": [
            "__future__",
            "__future__.annotations",
            "copy",
            "dataclasses",
            "dataclasses.asdict",
            "dataclasses.dataclass",
            "dataclasses.field",
            "enum",
            "enum.Enum",
            "hashlib",
            "json",
            "pathlib",
            "pathlib.Path",
            "seedcode.meshconcept.m5.representation_selector",
            "seedcode.meshconcept.m5.representation_selector.canonical_probes",
            "seedcode.meshconcept.persistence",
            "seedcode.meshconcept.persistence.canonical_json",
            "time",
            "typing",
            "typing.Any",
            "typing.Mapping",
            "typing.Sequence",
            "uuid"
          ],
          "violations": []
        },
        "symbolic_concept.py": {
          "imports": [
            "__future__",
            "__future__.annotations",
            "copy",
    
```

### stage_b_outputs

Records/objects: 1

### stage_c_outputs

Records/objects: 1

### stage_d_outputs

Records/objects: 1

### stage_e_outputs

Records/objects: 1

### stage_f_outputs

Records/objects: 1

### stage_g_outputs

Records/objects: 1

### stage_h

```json
{
  "stage": "stage_h_lifelong",
  "split": "confirmation_combined",
  "summary": {
    "n_opportunities": 2,
    "identifiable_opportunities": 2,
    "acquisition_success_rate": 1.0,
    "complete_acquisition_count": 2,
    "missed_acquisition_count": 0,
    "existing_degradation": 0.0,
    "downstream_mixed_task_success_rate": 1.0,
    "downstream_mixed_tasks_n": 2,
    "final_registry_summary": {
      "total_concepts": 2,
      "active_concepts": 2,
      "lifecycle_counts": {
        "ACTIVE": 2
      },
      "representation_counts": {
        "SYMBOLIC": 2
      },
      "storage_bytes": 1915,
      "loaded_concepts": 2,
      "snapshots": [
        "pre_promotion_sym_156b9fb1c3_1798814793643",
        "pre_promotion_sym_5722b398de_1798814791772"
      ],
      "registration_events": 2
    },
    "registry_growth": 2,
    "duplicate_creation_count": 0,
    "false_promotion_count": 0,
    "rollback_events": 0,
    "historical_final_evaluation": {
      "per_concept": {
        "sym_5722b398de": {
          "accuracy": 1.0,
          "rmse": 0.0,
          "success": true,
          "n": 16
        },
        "sym_156b9fb1c3": {
          "accuracy": 0.9999999999999997,
          "rmse": 5.894385141534759e-16,
          "success": true,
          "n": 16
        }
      },
      "n": 2,
      "success_rate": 1.0,
      "mean_accuracy": 0.9999999999999998
    },
    "baseline_historical_evaluation": {
      "per_concept": {},
      "n": 0,
      "success_rate": null,
      "mean_accuracy": null
    },
    "replay_comparison": {
      "cumulative_training_steps": 180,
      "cumulative_training_examples": 4800,
      "cumulative_training_seconds": 0.36967160017229617,
      "final_evaluation": {
        "per_task": {
          "sym_5722b398de": {
            "accuracy": 1.0,
            "n": 16
          },
          "sym_156b9fb1c3": {
            "accuracy": 1.0,
            "n": 16
          }
        },
        "mean_accuracy": 1.0,
        "retention": 1.0
      }
    },
    "checkpoints": [
      {
        "at_step": 2,
        "registry_count": 2,
        "active_count": 2,
        "acquisition_success_so_far": 1.0,
        "replay_steps": 180
      }
    ],
    "history": [
      {
        "step": 1,
        "environment": "categorical",
        "seed": 4024013,
        "status": "ACQUIRED",
        "created_concepts": [
          "sym_5722b398de"
        ],
        "selected_representation": "SYMBOLIC",
        "downstream_success": true,
        "registry_count": 1,
        "active_concept_count": 1,
        "cumulative_wall_seconds": 2.0751233000773937,
        "historical_evaluation": {
          "per_concept": {
            "sym_5722b398de": {
              "accuracy": 1.0,
              "rmse": 0.0,
              "success": true,
              "n": 16
            }
          },
          "n": 1,
          "success_rate": 1.0,
          "mean_accuracy": 1.0
        },
        "replay_training_steps": 60,
        "replay_training_e
```

### stage_i_baselines

```json
{
  "stage": "stage_i_baselines_architecture",
  "split": "confirmation_combined",
  "fixed_representation_arms": {
    "symbolic": {
      "n_applicable": 2,
      "success_rate": 1.0,
      "accuracy_mean": 0.9999999999999997
    },
    "neural": {
      "n_applicable": 3,
      "success_rate": 0.3333333333333333,
      "accuracy_mean": 0.8798159553284775
    },
    "hybrid": {
      "n_applicable": 3,
      "success_rate": 1.0,
      "accuracy_mean": 0.9818273054498713
    },
    "automatic_selection": {
      "n_applicable": 3,
      "success_rate": 1.0,
      "accuracy_mean": 0.9909001348610403
    }
  },
  "m4_discovery_without_acquisition": {
    "n_scenarios": 3,
    "downstream_success_rate": 1.0,
    "total_experiments_mean": 71.0,
    "total_experiments_sum": 213,
    "concept_created": false,
    "records": [
      {
        "baseline": "m4_discovery_without_permanent_acquisition",
        "n_downstream_tasks": 3,
        "downstream_success_rate": 1.0,
        "total_experiments": 105,
        "task_costs": [
          {
            "task": 0,
            "experiments": 36,
            "status": "VALIDATED",
            "success": true,
            "wall_seconds": 1.9517179999966174
          },
          {
            "task": 1,
            "experiments": 35,
            "status": "VALIDATED",
            "success": true,
            "wall_seconds": 1.0813931999728084
          },
          {
            "task": 2,
            "experiments": 34,
            "status": "VALIDATED",
            "success": true,
            "wall_seconds": 1.0447450999636203
          }
        ],
        "concept_created": false,
        "wall_seconds": 5.191104199970141,
        "note": "Each downstream task reruns discovery from scratch; no concept is registered or retrieved."
      },
      {
        "baseline": "m4_discovery_without_permanent_acquisition",
        "n_downstream_tasks": 3,
        "downstream_success_rate": 1.0,
        "total_experiments": 54,
        "task_costs": [
          {
            "task": 0,
            "experiments": 18,
            "status": "VALIDATED",
            "success": true,
            "wall_seconds": 0.47308719996362925
          },
          {
            "task": 1,
            "experiments": 18,
            "status": "VALIDATED",
            "success": true,
            "wall_seconds": 0.4687050001230091
          },
          {
            "task": 2,
            "experiments": 18,
            "status": "VALIDATED",
            "success": true,
            "wall_seconds": 0.47943770000711083
          }
        ],
        "concept_created": false,
        "wall_seconds": 2.5262271999381483,
        "note": "Each downstream task reruns discovery from scratch; no concept is registered or retrieved."
      },
      {
        "baseline": "m4_discovery_without_permanent_acquisition",
        "n_downstream_tasks": 3,
        "downstream_success_rate": 1.0,
        "total_experiments": 54,
        "task_costs": [
 
```

### stage_j_outputs

Records/objects: 1

## 4. Interpretation and limitations

- M5 discovers relationships in a declared primitive/expression language and selects among symbolic, neural, hybrid and compositional executable concepts. Novel composition/abstraction is distinguished from unrestricted invention, which is not claimed.
- Symbolic representations are preferred when equivalent; neural/hybrid candidates are selected when symbolic is inadequate on noisy/complex relationships. Where symbolic-only matches or exceeds automatic selection, this is reported as evidence against neural necessity for those tasks.
- Context-aware memory filters incompatible observations/hypotheses; contradictions remain preserved.
- M4 integrity audit qualifies same-seed M4 confirmation because a7f9afd was written after observing partial aborted confirmation behavior; historical M4 evidence is unchanged and fresh untouched-seed replication passed.
- Synthetic benchmarks are bounded; no general intelligence, consciousness or recursive self-improvement is claimed.

## 5. Reproduction

```powershell
.venv\Scripts\seedcode.exe mesh research-m5 --device cpu --smoke --output outputs/meshconcept/m5_smoke
.venv\Scripts\seedcode.exe mesh research-m5 --device cuda --max-hours 8 --stage all --output outputs/meshconcept/m5
```
