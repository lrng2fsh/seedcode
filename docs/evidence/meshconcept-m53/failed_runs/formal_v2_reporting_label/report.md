# MeshConcept M5.3 adaptive acquisition — independent report

## Decision: PIVOT

- Decision source: post_freeze_confirmation
- Decision rule: conventional_baseline_symbolic_first_fallback_equivalent_or_better
- Development decision: PIVOT

- GATE_E not satisfied
- GATE_J not satisfied
- accuracy-qualified conventional baseline symbolic_first_fallback matches or beats adaptive MeshConcept total acquisition cost

Gate table scope: **post-freeze confirmation**

| Gate | Result | Key metrics |
|---|---|---|
| A | PASS | {"satisfied": true, "requirements": 44, "required_requirements": 44, "all_required_covered": true, "all_negative_rejected": true} |
| B | PASS | {"satisfied": true, "status": "PASSED", "note": "requires actual learner workload executed under verified restricted context"} |
| C | PASS | cat=0.978125 num=0.9588461538461539 reuse=0.9629656862745098 threshold=1.0 |
| D | PASS | cost_reduction=0.7488567161244395 acc_diff=0.1550625 |
| E | FAIL | qualified=['symbolic_first_fallback'] best=symbolic_first_fallback reduction=-0.29192259552427546 frontier=['symbolic_abstractions', 'symbolic_cached', 'symbolic_first_fallback'] |
| F | PASS | n=125 acq=0.9950416666666666 ret=1.0 mixed=0.9976 |
| G | PASS | reuse_benefiting=3 neural_gain=0.7550000000000001 no_abstain_promotions=10 |
| H | PASS | promoted=80 fpr=0.0 upper5=True abstain=1.0 quarantine=True |
| I | PASS | adaptive_own=0.9939814814814815 n=45 depths=[1, 3, 5, 10, 20] per_arch={'adaptive_m53_mesh': {'n': 45, 'mean_accuracy': 0.9939814814814815}, 'symbolic_cached': {'n': 25, 'mean_accuracy': 0.8516666666666667}, 'symbolic_first_fallback': {'n': 25, 'mean_accuracy': 0.9858333333333333}, 'independent_neural_matched': {'n': 25, 'mean_accuracy': 1.0}, 'original_m52_mesh': {'n': 25, 'mean_accuracy': 1.0}} |
| J | FAIL | pred=1.0 attempts=25 success=17 rate=0.68 controls=['invalid_action', 'unexpected_change', 'unreachable_goal', 'wrong_prediction'] |
| K | PASS | status=PASSED hist=True neural=True retention=True |

## Stage outcomes

```json
{
  "A": {
    "status": "COMPLETE",
    "mutation_rejected": 63,
    "mutation_total": 63,
    "requirements_all_rejected": 44,
    "requirements_total": 44,
    "threshold_weakness_reproduced": 1,
    "benchmark_leakage_passed": true
  },
  "B": {
    "status": "PASSED",
    "actual_workload_accuracy": 1.0,
    "protected_files_hashed": 7
  },
  "C": {
    "status": "COMPLETE",
    "acquisition_rows": 120,
    "gap_diagnosis_accuracy": 1.0,
    "gap_diagnosis_action_accuracy": 1.0,
    "promotion_rows": 111,
    "promoted": 80,
    "false_promotions": 2
  },
  "D": {
    "status": "COMPLETE",
    "baseline_rows": 1000,
    "baseline_wall_seconds": 358.89557350007817,
    "policy_rows": 275,
    "adaptive_cost_reduction_vs_eager": 0.7932099553838118,
    "adaptive_vs_fixed_cost_ratio": 1.0870712614745541,
    "learned_controller_justified": false,
    "neural_methods": 50
  },
  "E": {
    "status": "COMPLETE",
    "continual_rows": 125,
    "ablation_rows": 495,
    "composition_rows": 145,
    "adaptive_own_composition_accuracy": 1.0,
    "sizes": [
      10,
      25,
      50,
      100
    ],
    "ablation_reuse_cost_ratios": {
      "no_persistent_memory": {
        "full_related_seconds": 0.5059319990687072,
        "ablation_related_seconds": 0.9308078004978597,
        "cost_ratio_ablation_to_full": 1.8397883553743217,
        "full_related_accuracy": 0.9880952380952381,
        "ablation_related_accuracy": 0.9946428571428572,
        "cost_reduction_fraction": 0.4564592187580506
      },
      "no_concept_retrieval": {
        "full_related_seconds": 0.5059319990687072,
        "ablation_related_seconds": 1.0132922008633614,
        "cost_ratio_ablation_to_full": 2.002822914400702,
        "full_related_accuracy": 0.9880952380952381,
        "ablation_related_accuracy": 0.9946428571428572,
        "cost_reduction_fraction": 0.5007047338984402
      },
      "no_related_adaptation": {
        "full_related_seconds": 0.5059319990687072,
        "ablation_related_seconds": 1.037071599625051,
        "cost_ratio_ablation_to_full": 2.0498240900635607,
        "full_related_accuracy": 0.9880952380952381,
        "ablation_related_accuracy": 0.9946428571428572,
        "cost_reduction_fraction": 0.5121532599565692
      },
      "no_compositional_reuse": {
        "full_related_seconds": 0.5059319990687072,
        "ablation_related_seconds": 0.5259715998545289,
        "cost_ratio_ablation_to_full": 1.0396092771809442,
        "full_related_accuracy": 0.9880952380952381,
        "ablation_related_accuracy": 0.9880952380952381,
        "cost_reduction_fraction": 0.03810015748257922
      },
      "no_symbolic_discovery": {
        "full_related_seconds": 0.5059319990687072,
        "ablation_related_seconds": 11.979989899555221,
        "cost_ratio_ablation_to_full": 23.679051575325044,
        "full_related_accuracy": 0.9880952380952381,
        "ablation_related_accuracy": 0.8635416666666667,
        "cost_reduction_fraction": 0.9577685788293118
      },
      "no_neural_fallback": {
        "full_related_seconds": 0.5059319990687072,
        "ablation_related_seconds": 0.46111109969206154,
        "cost_ratio_ablation_to_full": 0.9114092418365519,
        "full_related_accuracy": 0.9880952380952381,
        "ablation_related_accuracy": 0.9880952380952381,
        "cost_reduction_fraction": -0.09720195286250521
      },
      "no_uncertainty_abstention": {
        "full_related_seconds": 0.5059319990687072,
        "ablation_related_seconds": 0.4415894001722336,
        "cost_ratio_ablation_to_full": 0.8728236225126853,
        "full_related_accuracy": 0.9880952380952381,
        "ablation_related_accuracy": 0.9880952380952381,
        "cost_reduction_fraction": -0.14570684638575582
      },
      "no_progressive_budget_allocation": {
        "full_related_seconds": 0.5059319990687072,
        "ablation_related_seconds": 35.74528979952447,
        "cost_ratio_ablation_to_full": 70.65236013006195,
        "full_related_accuracy": 0.9880952380952381,
        "ablation_related_accuracy": 0.9946428571428572,
        "cost_reduction_fraction": 0.9858461911511642
      }
    }
  },
  "F": {
    "status": "COMPLETE",
    "external_rows": 90,
    "external_plan_success_rate": 0.76,
    "historical_errors": [],
    "historical_rows": 4
  },
  "G": {
    "status": "COMPLETE",
    "freeze_manifest": "docs\\evidence\\meshconcept-m53\\freeze_manifest.json",
    "freeze_verified": true,
    "note": "freeze manifest is committed externally before untouched confirmation; confirmation verifies hashes before executing any module"
  },
  "H": {
    "status": "COMPLETE",
    "decision": "PIVOT",
    "decision_reasons": [
      "GATE_E not satisfied",
      "GATE_J not satisfied",
      "accuracy-qualified conventional baseline symbolic_first_fallback matches or beats adaptive MeshConcept total acquisition cost"
    ],
    "decision_rule": "conventional_baseline_symbolic_first_fallback_equivalent_or_better",
    "gate_status": {
      "gate_a": true,
      "gate_b": true,
      "gate_c": true,
      "gate_d": true,
      "gate_e": false,
      "gate_f": true,
      "gate_g": true,
      "gate_h": true,
      "gate_i": true,
      "gate_j": false,
      "gate_k": true
    },
    "seeds": [
      969547017,
      1132222694,
      874419013,
      1146559417,
      839851332
    ],
    "freeze_manifest_sha256": "832b989622163d7da2f2d81ebde96dbda0cb1cf7a658517d6f7a682a5f784928",
    "confirmation_manifest_sha256": "084ad8eac25a02ce0f5ae6ecff97a55ea6f7bc7733c0fa2fc766aecdadffecbb"
  },
  "I": {
    "status": "COMPLETE",
    "decision": "PIVOT",
    "rule": "conventional_baseline_symbolic_first_fallback_equivalent_or_better",
    "gate_scope": "post_freeze_confirmation",
    "all_gates_passed": false,
    "ledger_valid": true
  }
}
```

## Resource summary

```json
{
  "by_architecture": {
    "adaptive_m53_mesh": {
      "cold": {
        "acquisition_seconds": {
          "n": 50,
          "mean": 0.2599044720362872,
          "median": 0.08420350006781518,
          "std": 0.35843936472823834,
          "p10": 0.01996730996761471,
          "p25": 0.024550225061830133,
          "p75": 0.33899927500169724,
          "p90": 0.9457322899485008,
          "min": 0.01797169982455671,
          "max": 1.08351149992086
        },
        "reuse_seconds": {
          "n": 50,
          "mean": 0.0,
          "median": 0.0,
          "std": 0.0,
          "p10": 0.0,
          "p25": 0.0,
          "p75": 0.0,
          "p90": 0.0,
          "min": 0.0,
          "max": 0.0
        },
        "wall_seconds": {
          "n": 50,
          "mean": 0.2599044720362872,
          "median": 0.08420350006781518,
          "std": 0.35843936472823834,
          "p10": 0.01996730996761471,
          "p25": 0.024550225061830133,
          "p75": 0.33899927500169724,
          "p90": 0.9457322899485008,
          "min": 0.01797169982455671,
          "max": 1.08351149992086
        },
        "training_seconds": {
          "n": 50,
          "mean": 0.07131840399466455,
          "median": 0.037121300119906664,
          "std": 0.09279441602592878,
          "p10": 0.006619819859042764,
          "p25": 0.008161275007296354,
          "p75": 0.09399735007900745,
          "p90": 0.1339143999153751,
          "min": 0.0031707999296486378,
          "max": 0.35343689983710647
        },
        "inference_seconds": {
          "n": 50,
          "mean": 0.005833710003644228,
          "median": 0.0008046999573707581,
          "std": 0.009997127185043243,
          "p10": 0.0004974699346348644,
          "p25": 0.0005349750281311572,
          "p75": 0.002420550095848739,
          "p90": 0.025298190093599262,
          "min": 0.00020569982007145882,
          "max": 0.028385400073602796
        },
        "peak_cpu_bytes": {
          "n": 50,
          "mean": 2043692892.16,
          "median": 2040393728.0,
          "std": 6331415.533768988,
          "p10": 2038308864.0,
          "p25": 2038308864.0,
          "p75": 2048646144.0,
          "p90": 2053682790.4,
          "min": 2038308864.0,
          "max": 2056802304.0
        },
        "peak_gpu_bytes": {
          "n": 50,
          "mean": 17264578.56,
          "median": 17039360.0,
          "std": 455072.08189509175,
          "p10": 17039360.0,
          "p25": 17039360.0,
          "p75": 17039360.0,
          "p90": 18159104.0,
          "min": 17039360.0,
          "max": 18182656.0
        },
        "storage_bytes": {
          "n": 50,
          "mean": 12283.78,
          "median": 10447.0,
          "std": 6964.698086809518,
          "p10": 6352.8,
          "p25": 6468.25,
          "p75": 11607.25,
          "p90": 24627.0,
          "min": 6331.0,
          "max": 27802.0
        },
        "active_parameters": {
          "n": 50,
          "mean": 373.3,
          "median": 0.0,
          "std": 795.2250419516093,
          "p10": 0.0,
          "p25": 0.0,
          "p75": 0.0,
          "p90": 1801.0,
          "min": 0.0,
          "max": 2324.0
        },
        "total_parameters": {
          "n": 50,
          "mean": 373.3,
          "median": 0.0,
          "std": 795.2250419516093,
          "p10": 0.0,
          "p25": 0.0,
          "p75": 0.0,
          "p90": 1801.0,
          "min": 0.0,
          "max": 2324.0
        },
        "external_queries": {
          "n": 50,
          "mean": 187.6,
          "median": 188.0,
          "std": 29.551753288916373,
          "p10": 160.0,
          "p25": 160.0,
          "p75": 208.0,
          "p90": 212.80000000000007,
          "min": 160.0,
          "max": 256.0
        },
        "optimizer_updates": {
          "n": 50,
          "mean": 58.8,
          "median": 0.0,
          "std": 123.90977626104093,
          "p10": 0.0,
          "p25": 0.0,
          "p75": 0.0,
          "p90": 320.0,
          "min": 0.0,
          "max": 320.0
        },
        "estimated_flops": {
          "n": 50,
          "mean": 22572139.2,
          "median": 6.0,
          "std": 48930487.13239359,
          "p10": 6.0,
          "p25": 6.0,
          "p75": 6.0,
          "p90": 110653440.0,
          "min": 6.0,
          "max": 142786560.0
        },
        "accuracy": {
          "n": 50,
          "mean": 0.9495,
          "median": 0.9791666666666666,
          "std": 0.0656691016374059,
          "p10": 0.875,
          "p25": 0.92265625,
          "p75": 1.0,
          "p90": 1.0,
          "min": 0.75,
          "max": 1.0
        },
        "n": 50
      },
      "warm": {
        "acquisition_seconds": {
          "n": 50,
          "mean": 0.0,
          "median": 0.0,
          "std": 0.0,
          "p10": 0.0,
          "p25": 0.0,
          "p75": 0.0,
          "p90": 0.0,
          "min": 0.0,
          "max": 0.0
        },
        "reuse_seconds": {
          "n": 50,
          "mean": 0.009868238004855812,
          "median": 0.003373350016772747,
          "std": 0.01283345601417368,
          "p10": 0.0029666701098904013,
          "p25": 0.003106524993199855,
          "p75": 0.005347825004719198,
          "p90": 0.035032570059411225,
          "min": 0.002728399820625782,
          "max": 0.039176000049337745
        },
        "wall_seconds": {
          "n": 50,
          "mean": 0.009868238004855812,
          "median": 0.003373350016772747,
          "std": 0.01283345601417368,
          "p10": 0.0029666701098904013,
          "p25": 0.003106524993199855,
          "p75": 0.005347825004719198,
          "p90": 0.035032570059411225,
          "min": 0.002728399820625782,
          "max": 0.039176000049337745
        },
        "training_seconds": {
          "n": 50,
          "mean": 0.0,
          "median": 0.0,
          "std": 0.0,
          "p10": 0.0,
          "p25": 0.0,
          "p75": 0.0,
          "p90": 0.0,
          "min": 0.0,
          "max": 0.0
        },
        "inference_seconds": {
          "n": 50,
          "mean": 0.00567888199351728,
          "median": 0.0006018499843776226,
          "std": 0.01002540166671363,
          "p10": 0.0004176200833171607,
          "p25": 0.0004663750296458602,
          "p75": 0.002285724855028093,
          "p90": 0.025329450028948486,
          "min": 0.00015760003589093685,
          "max": 0.028847499983385205
        },
        "peak_cpu_bytes": {
          "n": 50,
          "mean": 2043720990.72,
          "median": 2040432640.0,
          "std": 6354106.588721984,
          "p10": 2038308864.0,
          "p25": 2038308864.0,
          "p75": 2048686080.0,
          "p90": 2053741363.2,
          "min": 2038308864.0,
          "max": 2056892416.0
        },
        "peak_gpu_bytes": {
          "n": 50,
          "mean": 17255096.32,
          "median": 17039360.0,
          "std": 435862.04484078847,
          "p10": 17039360.0,
          "p25": 17039360.0,
          "p75": 17039360.0,
          "p90": 18117120.0,
          "min": 17039360.0,
          "max": 18123264.0
        },
        "storage_bytes": {
          "n": 50,
          "mean": 12283.78,
          "median": 10447.0,
          "std": 6964.698086809518,
          "p10": 6352.8,
          "p25": 6468.25,
          "p75": 11607.25,
          "p90": 24627.0,
          "min": 6331.0,
          "max": 27802.0
        },
        "active_parameters": {
          "n": 50,
          "mean": 373.3,
          "median": 0.0,
          "std": 795.2250419516093,
          "p10": 0.0,
          "p25": 0.0,
          "p75": 0.0,
          "p90": 1801.0,
          "min": 0.0,
          "max": 2324.0
        },
        "total_parameters": {
          "n": 50,
          "mean": 373.3,
          "median": 0.0,
          "std": 795.2250419516093,
          "p10": 0.0,
          "p25": 0.0,
          "p75": 0.0,
          "p90": 1801.0,
          "min": 0.0,
          "max": 2324.0
        },
        "external_queries": {
          "n": 50,
          "mean": 187.6,
          "median": 188.0,
          "std": 29.551753288916373,
          "p10": 160.0,
          "p25": 160.0,
          "p75": 208.0,
          "p90": 212.80000000000007,
          "min": 160.0,
          "max": 256.0
        },
        "optimizer_updates": {
          "n": 50,
          "mean": 0.0,
          "median": 0.0,
          "std": 0.0,
          "p10": 0.0,
          "p25": 0.0,
          "p75": 0.0,
          "p90": 0.0,
          "min": 0.0,
          "max": 0.0
        },
        "estimated_flops": {
          "n": 50,
          "mean": 2244.6,
          "median": 6.0,
          "std": 4769.051080045341,
          "p10": 6.0,
          "p25": 6.0,
          "p75": 6.0,
          "p90": 10806.0,
          "min": 6.0,
          "max": 13944.0
        },
        "accuracy": {
          "n": 50,
          "mean": 0.9495,
          "median": 0.9791666666666666,
          "std": 0.0656691016374059,
          "p10": 0.875,
          "p25": 0.92265625,
          "p75": 1.0,
          "p90": 1.0,
          "min": 0.75,
          "max": 1.0
        },
        "n": 50
      },
      "unknown_rows": 0
    },
    "conventional_hybrid": {
      "cold": {
        "acquisition_seconds": {
          "n": 50,
          "mean": 1.0878414020128548,
          "median": 1.2271913000149652,
          "std": 0.30445205666774944,
          "p10": 0.6266446099616587,
          "p25": 0.6556408251053654,
          "p75": 1.262292025028728,
          "p90": 1.3262138901045548,
          "min": 0.5572901000268757,
          "max": 1.6468313001096249
        },
        "reuse_seconds": {
          "n": 50,
          "mean": 0.0,
          "median": 0.0,
          "std": 0.0,
          "p10": 0.0,
          "p25": 0.0,
          "p75": 0.0,
          "p90": 0.0,
          "min": 0.0,
          "max": 0.0
        },
        "wall_seconds": {
          "n": 50,
          "mean": 1.0878414020128548,
          "median": 1.2271913000149652,
          "std": 0.30445205666774944,
          "p10": 0.6266446099616587,
          "p25": 0.6556408251053654,
          "p75": 1.262292025028728,
          "p90": 1.3262138901045548,
          "min": 0.5572901000268757,
          "max": 1.6468313001096249
        },
        "training_seconds": {
          "n": 50,
          "mean": 0.9903959700092674,
          "median": 1.1323656999738887,
          "std": 0.29542999985147406,
          "p10": 0.5453381097875536,
          "p25": 0.5809034502017312,
          "p75": 1.1572433252003975,
          "p90": 1.2109328399877997,
          "min": 0.5323262002784759,
          "max": 1.5316063000354916
        },
        "inference_seconds": {
          "n": 50,
          "mean": 0.019878709986805916,
          "median": 0.024593250011093915,
          "std": 0.012736605851712317,
          "p10": 0.0007818799465894699,
          "p25": 0.003256749943830073,
          "p75": 0.028682024858426303,
          "p90": 0.032130889920517804,
          "min": 0.000573200173676014,
          "max": 0.04197769984602928
        },
        "peak_cpu_bytes": {
          "n": 50,
          "mean": 2043624488.96,
          "median": 2040313856.0,
          "std": 6280928.092704489,
          "p10": 2038308864.0,
          "p25": 2038308864.0,
          "p75": 2048558080.0,
          "p90": 2053505433.6,
          "min": 2038308864.0,
          "max": 2056671232.0
        },
        "peak_gpu_bytes": {
          "n": 50,
          "mean": 18172467.2,
          "median": 18173440.0,
          "std": 2441.810502600938,
          "p10": 18169702.4,
          "p25": 18170368.0,
          "p75": 18174464.0,
          "p90": 18175078.4,
          "min": 18168320.0,
          "max": 18176000.0
        },
        "storage_bytes": {
          "n": 50,
          "mean": 9098.0,
          "median": 12269.0,
          "std": 5489.7770335006335,
          "p10": 829.0,
          "p25":
```

## Statistical summary

```json
{
  "gate_status": {
    "gate_a": true,
    "gate_b": true,
    "gate_c": true,
    "gate_d": true,
    "gate_e": false,
    "gate_f": true,
    "gate_g": true,
    "gate_h": true,
    "gate_i": true,
    "gate_j": false,
    "gate_k": true
  },
  "gate_d": {
    "satisfied": true,
    "paired_scenarios": 50,
    "distinct_seeds": 5,
    "matched_information_budget": true,
    "adaptive_cumulative_acquisition_seconds": 14.904711900046095,
    "original_cumulative_acquisition_seconds": 59.34744369843975,
    "cost_reduction_fraction": 0.7488567161244395,
    "accuracy_diff_adaptive_minus_original": {
      "n": 50,
      "mean": 0.1550625,
      "median": 0.0,
      "std": 0.31636680846875925,
      "p10": -0.10093749999999997,
      "p25": 0.0,
      "p75": 0.2083333333333333,
      "p90": 0.6979166666666669,
      "min": -0.17500000000000004,
      "max": 0.9166666666666667
    },
    "accuracy_diff_bootstrap_ci95": {
      "n": 50,
      "mean": 0.1550625,
      "ci95": [
        0.0738125,
        0.2476875
      ],
      "n_boot": 2000,
      "method": "paired percentile bootstrap"
    },
    "thresholds": {
      "min_cost_reduction": 0.3,
      "max_accuracy_degradation": 0.02,
      "paired_seeds_min": 5
    }
  },
  "gate_e_pareto": {
    "architecture_metrics": {
      "symbolic_cached": {
        "n_paired": 50,
        "total_acquisition_seconds": 2.2762837992049754,
        "median_acquisition_seconds": 0.020380100002512336,
        "mean_accuracy": 0.47391666666666665,
        "median_accuracy": 0.3333333333333333,
        "paired_accuracy_diff_adaptive_minus_baseline": {
          "n": 50,
          "mean": 0.4768958333333333,
          "median": 0.5833333333333333,
          "std": 0.34587115411278124,
          "p10": 0.0,
          "p25": 0.0,
          "p75": 0.7281249999999999,
          "p90": 0.875,
          "min": 0.0,
          "max": 0.9583333333333334
        },
        "median_storage_bytes": 884.0,
        "median_peak_cpu_bytes": 2207350784.0,
        "warm_reuse_measured_rows": 50,
        "total_warm_reuse_seconds": 0.20042510027997196,
        "median_warm_reuse_seconds": 0.003627750091254711,
        "mean_warm_accuracy": 0.47391666666666665,
        "mean_warm_reuse_cost_included_in_cold_comparison": false
      },
      "symbolic_abstractions": {
        "n_paired": 50,
        "total_acquisition_seconds": 4.690533298999071,
        "median_acquisition_seconds": 0.05894894991070032,
        "mean_accuracy": 0.8660625000000001,
        "median_accuracy": 0.9583333333333334,
        "paired_accuracy_diff_adaptive_minus_baseline": {
          "n": 50,
          "mean": 0.08474999999999999,
          "median": 0.0,
          "std": 0.1762681014650816,
          "p10": 0.0,
          "p25": 0.0,
          "p75": 0.0,
          "p90": 0.4275,
          "min": 0.0,
          "max": 0.55
        },
        "median_storage_bytes": 2478.0,
        "median_peak_cpu_bytes": 2207350784.0,
        "warm_reuse_measured_rows": 50,
        "total_warm_reuse_seconds": 0.16820160043425858,
        "median_warm_reuse_seconds": 0.0030828500166535378,
        "mean_warm_accuracy": 0.8660625000000001,
        "mean_warm_reuse_cost_included_in_cold_comparison": false
      },
      "symbolic_first_fallback": {
        "n_paired": 50,
        "total_acquisition_seconds": 11.536845900584012,
        "median_acquisition_seconds": 0.06998765002936125,
        "mean_accuracy": 0.9508125,
        "median_accuracy": 0.9791666666666666,
        "paired_accuracy_diff_adaptive_minus_baseline": {
          "n": 50,
          "mean": 0.0,
          "median": 0.0,
          "std": 0.0,
          "p10": 0.0,
          "p25": 0.0,
          "p75": 0.0,
          "p90": 0.0,
          "min": 0.0,
          "max": 0.0
        },
        "median_storage_bytes": 2495.5,
        "median_peak_cpu_bytes": 2207350784.0,
        "warm_reuse_measured_rows": 50,
        "total_warm_reuse_seconds": 0.4935603002086282,
        "median_warm_reuse_seconds": 0.003548449953086674,
        "mean_warm_accuracy": 0.9508125,
        "mean_warm_reuse_cost_included_in_cold_comparison": false
      },
      "shared_monolithic_conditioned": {
        "n_paired": 50,
        "total_acquisition_seconds": 33.43851739936508,
        "median_acquisition_seconds": 0.6418874500086531,
        "mean_accuracy": 0.7765833333333333,
        "median_accuracy": 0.95,
        "paired_accuracy_diff_adaptive_minus_baseline": {
          "n": 50,
          "mean": 0.17422916666666666,
          "median": 0.0,
          "std": 0.32549312365055044,
          "p10": -0.10093749999999997,
          "p25": 0.0,
          "p75": 0.28125,
          "p90": 0.7375,
          "min": -0.17500000000000004,
          "max": 0.8958333333333334
        },
        "median_storage_bytes": 12337.5,
        "median_peak_cpu_bytes": 2207350784.0,
        "warm_reuse_measured_rows": 50,
        "total_warm_reuse_seconds": 1.8942490986082703,
        "median_warm_reuse_seconds": 0.03645150002557784,
        "mean_warm_accuracy": 0.7765833333333333,
        "mean_warm_reuse_cost_included_in_cold_comparison": false
      },
      "monolithic_replay": {
        "n_paired": 50,
        "total_acquisition_seconds": 33.44632050045766,
        "median_acquisition_seconds": 0.6436273499857634,
        "mean_accuracy": 0.77225,
        "median_accuracy": 0.95,
        "paired_accuracy_diff_adaptive_minus_baseline": {
          "n": 50,
          "mean": 0.17856249999999999,
          "median": 0.0,
          "std": 0.33237026651813256,
          "p10": -0.10093749999999997,
          "p25": 0.0,
          "p75": 0.22187499999999996,
          "p90": 0.7958333333333335,
          "min": -0.17500000000000004,
          "max": 0.9166666666666667
        },
        "median_storage_bytes": 11581.5,
        "median_peak_cpu_bytes": 2207350784.0,
        "warm_reuse_measured_rows": 50,
        "total_warm_reuse_seconds": 1.887082599569112,
        "median_warm_reuse_seconds": 0.03577859990764409,
        "mean_warm_accuracy": 0.77225,
        "mean_warm_reuse_cost_included_in_cold_comparison": false
      },
      "conventional_modular": {
        "n_paired": 50,
        "total_acquisition_seconds": 39.466154599096626,
        "median_acquisition_seconds": 0.7686118499841541,
        "mean_accuracy": 0.8449791666666667,
        "median_accuracy": 0.8979166666666667,
        "paired_accuracy_diff_adaptive_minus_baseline": {
          "n": 50,
          "mean": 0.10583333333333332,
          "median": 0.05625000000000002,
          "std": 0.16174999715239005,
          "p10": -0.02666666666666668,
          "p25": 0.0,
          "p75": 0.21562499999999998,
          "p90": 0.3125,
          "min": -0.109375,
          "max": 0.6875
        },
        "median_storage_bytes": 12750.5,
        "median_peak_cpu_bytes": 2207350784.0,
        "warm_reuse_measured_rows": 50,
        "total_warm_reuse_seconds": 2.239550201687962,
        "median_warm_reuse_seconds": 0.043713049963116646,
        "mean_warm_accuracy": 0.8449791666666667,
        "mean_warm_reuse_cost_included_in_cold_comparison": false
      },
      "independent_neural_matched": {
        "n_paired": 50,
        "total_acquisition_seconds": 42.01789859961718,
        "median_acquisition_seconds": 0.8064344499725848,
        "mean_accuracy": 0.6857500000000001,
        "median_accuracy": 0.825,
        "paired_accuracy_diff_adaptive_minus_baseline": {
          "n": 50,
          "mean": 0.2650625,
          "median": 0.12083333333333329,
          "std": 0.33383606394667964,
          "p10": -0.027500000000000004,
          "p25": 0.0,
          "p75": 0.5208333333333333,
          "p90": 0.8354166666666667,
          "min": -0.109375,
          "max": 0.9166666666666667
        },
        "median_storage_bytes": 20529.5,
        "median_peak_cpu_bytes": 2207350784.0,
        "warm_reuse_measured_rows": 50,
        "total_warm_reuse_seconds": 5.337548000505194,
        "median_warm_reuse_seconds": 0.10284365003462881,
        "mean_warm_accuracy": 0.6857500000000001,
        "mean_warm_reuse_cost_included_in_cold_comparison": false
      },
      "conventional_hybrid": {
        "n_paired": 50,
        "total_acquisition_seconds": 57.5826241991017,
        "median_acquisition_seconds": 1.24830400000792,
        "mean_accuracy": 0.7957500000000001,
        "median_accuracy": 1.0,
        "paired_accuracy_diff_adaptive_minus_baseline": {
          "n": 50,
          "mean": 0.1550625,
          "median": 0.0,
          "std": 0.31636680846875925,
          "p10": -0.10093749999999997,
          "p25": 0.0,
          "p75": 0.2083333333333333,
          "p90": 0.6979166666666669,
          "min": -0.17500000000000004,
          "max": 0.9166666666666667
        },
        "median_storage_bytes": 11594.0,
        "median_peak_cpu_bytes": 2207350784.0,
        "warm_reuse_measured_rows": 50,
        "total_warm_reuse_seconds": 1.4284784004557878,
        "median_warm_reuse_seconds": 0.035027300007641315,
        "mean_warm_accuracy": 0.7957500000000001,
        "mean_warm_reuse_cost_included_in_cold_comparison": false
      },
      "original_m52_mesh": {
        "n_paired": 50,
        "total_acquisition_seconds": 59.34744369843975,
        "median_acquisition_seconds": 1.2796841498930007,
        "mean_accuracy": 0.7957500000000001,
        "median_accuracy": 1.0,
        "paired_accuracy_diff_adaptive_minus_baseline": {
          "n": 50,
          "mean": 0.1550625,
          "median": 0.0,
          "std": 0.31636680846875925,
          "p10": -0.10093749999999997,
          "p25": 0.0,
          "p75": 0.2083333333333333,
          "p90": 0.6979166666666669,
          "min": -0.17500000000000004,
          "max": 0.9166666666666667
        },
        "median_storage_bytes": 22091.0,
        "median_peak_cpu_bytes": 2207350784.0,
        "warm_reuse_measured_rows": 50,
        "total_warm_reuse_seconds": 1.4275436003226787,
        "median_warm_reuse_seconds": 0.035753399948589504,
        "mean_warm_accuracy": 0.7957500000000001,
        "mean_warm_reuse_cost_included_in_cold_comparison": false
      },
      "adaptive_m53_mesh": {
        "n_paired": 50,
        "total_acquisition_seconds": 14.904711900046095,
        "median_acquisition_seconds": 0.07936205004807562,
        "mean_accuracy": 0.9508125,
        "median_accuracy": 0.9791666666666666,
        "paired_accuracy_diff_adaptive_minus_baseline": {
          "n": 50,
          "mean": 0.0,
          "median": 0.0,
          "std": 0.0,
          "p10": 0.0,
          "p25": 0.0,
          "p75": 0.0,
          "p90": 0.0,
          "min": 0.0,
          "max": 0.0
        },
        "median_storage_bytes": 10458.5,
        "median_peak_cpu_bytes": 2207350784.0,
        "warm_reuse_measured_rows": 50,
        "total_warm_reuse_seconds": 0.5487652998417616,
        "median_warm_reuse_seconds": 0.003812149981968105,
        "mean_warm_accuracy": 0.9508125,
        "mean_warm_reuse_cost_included_in_cold_comparison": false
      }
    },
    "pareto_frontier": [
      "symbolic_abstractions",
      "symbolic_cached",
      "symbolic_first_fallback"
    ],
    "accuracy_qualified_baselines": [
      "symbolic_first_fallback"
    ]
  },
  "gate_h_false_promotion_interval": {
    "n": 80,
    "successes": 0,
    "rate": 0.0,
    "wilson_95": [
      0.0,
      0.0458181295355271
    ],
    "exact_binomial_95": [
      0.0,
      0.0450640350676923
    ],
    "failed_runs": 0,
    "missing_observations": 0,
    "censored_experiments": 0,
    "cluster_bootstrap": null,
    "threshold_sensitivity": {
      "all_success": false,
      "wilson_lower_bound": 0.0
    }
  },
  "methods": {
    "binary": "Wilson 95% + exact binomial 95%",
    "paired": "paired percentile bootstrap 2000 resamples seed 5100",
    "grouping": "family:scenario:seed paired"
  }
}
```

## Record integrity issues: 0
