# MeshConcept M5.3 adaptive acquisition — independent report

## Decision: PIVOT

- Decision source: post_freeze_confirmation
- Decision rule: conventional_baseline_symbolic_first_fallback_equivalent_or_better
- Development decision: PIVOT

- GATE_E not satisfied
- GATE_G not satisfied
- GATE_H not satisfied
- GATE_J not satisfied
- accuracy-qualified conventional baseline symbolic_first_fallback matches or beats adaptive MeshConcept total acquisition cost

Gate table scope: **post-freeze confirmation**

| Gate | Result | Key metrics |
|---|---|---|
| A | PASS | {"satisfied": true, "requirements": 44, "required_requirements": 44, "all_required_covered": true, "all_negative_rejected": true} |
| B | PASS | {"satisfied": true, "status": "PASSED", "note": "requires actual learner workload executed under verified restricted context"} |
| C | PASS | cat=0.9916666666666666 num=0.9358974358974359 reuse=0.9556862745098039 threshold=0.98 |
| D | PASS | cost_reduction=0.7952308756462534 acc_diff=0.1155 |
| E | FAIL | qualified=['symbolic_first_fallback'] best=symbolic_first_fallback reduction=-0.23452863504114574 frontier=['symbolic_abstractions', 'symbolic_cached', 'symbolic_first_fallback'] |
| F | PASS | n=125 acq=0.9906666666666666 ret=1.0 mixed=0.9956 |
| G | FAIL | reuse_benefiting=2 neural_gain=0.42499999999999993 no_abstain_promotions=10 |
| H | FAIL | promoted=80 fpr=0.025 upper5=False abstain=1.0 quarantine=True |
| I | PASS | adaptive_own=1.0 n=45 depths=[1, 3, 5, 10, 20] per_arch={'adaptive_m53_mesh': {'n': 45, 'mean_accuracy': 1.0}, 'symbolic_cached': {'n': 25, 'mean_accuracy': 0.835}, 'symbolic_first_fallback': {'n': 25, 'mean_accuracy': 0.9958333333333332}, 'independent_neural_matched': {'n': 25, 'mean_accuracy': 1.0}, 'original_m52_mesh': {'n': 25, 'mean_accuracy': 1.0}} |
| J | FAIL | pred=1.0 attempts=25 success=15 rate=0.6 controls=['invalid_action', 'unexpected_change', 'unreachable_goal', 'wrong_prediction'] |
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
    "baseline_wall_seconds": 353.95439090020955,
    "policy_rows": 275,
    "adaptive_cost_reduction_vs_eager": 0.792316418340864,
    "adaptive_vs_fixed_cost_ratio": 1.0954247575051022,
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
        "full_related_seconds": 0.46443910035304725,
        "ablation_related_seconds": 0.8111331004183739,
        "cost_ratio_ablation_to_full": 1.7464789243665841,
        "full_related_accuracy": 0.9880952380952381,
        "ablation_related_accuracy": 0.9946428571428572,
        "cost_reduction_fraction": 0.42741937160067267
      },
      "no_concept_retrieval": {
        "full_related_seconds": 0.46443910035304725,
        "ablation_related_seconds": 0.9351095000747591,
        "cost_ratio_ablation_to_full": 2.013416827661426,
        "full_related_accuracy": 0.9880952380952381,
        "ablation_related_accuracy": 0.9946428571428572,
        "cost_reduction_fraction": 0.5033318554501727
      },
      "no_related_adaptation": {
        "full_related_seconds": 0.46443910035304725,
        "ablation_related_seconds": 0.9152271992061287,
        "cost_ratio_ablation_to_full": 1.9706075533055059,
        "full_related_accuracy": 0.9880952380952381,
        "ablation_related_accuracy": 0.9946428571428572,
        "cost_reduction_fraction": 0.49254228812703194
      },
      "no_compositional_reuse": {
        "full_related_seconds": 0.46443910035304725,
        "ablation_related_seconds": 0.47355209942907095,
        "cost_ratio_ablation_to_full": 1.019621515649945,
        "full_related_accuracy": 0.9880952380952381,
        "ablation_related_accuracy": 0.9880952380952381,
        "cost_reduction_fraction": 0.019243920757632815
      },
      "no_symbolic_discovery": {
        "full_related_seconds": 0.46443910035304725,
        "ablation_related_seconds": 11.379130099900067,
        "cost_ratio_ablation_to_full": 24.500801270285223,
        "full_related_accuracy": 0.9880952380952381,
        "ablation_related_accuracy": 0.8635416666666667,
        "cost_reduction_fraction": 0.959185008320001
      },
      "no_neural_fallback": {
        "full_related_seconds": 0.46443910035304725,
        "ablation_related_seconds": 0.4669447001069784,
        "cost_ratio_ablation_to_full": 1.0053948940819721,
        "full_related_accuracy": 0.9880952380952381,
        "ablation_related_accuracy": 0.9880952380952381,
        "cost_reduction_fraction": 0.005365945375024328
      },
      "no_uncertainty_abstention": {
        "full_related_seconds": 0.46443910035304725,
        "ablation_related_seconds": 0.43463659984990954,
        "cost_ratio_ablation_to_full": 0.9358311983627496,
        "full_related_accuracy": 0.9880952380952381,
        "ablation_related_accuracy": 0.9880952380952381,
        "cost_reduction_fraction": -0.06856877794789762
      },
      "no_progressive_budget_allocation": {
        "full_related_seconds": 0.46443910035304725,
        "ablation_related_seconds": 33.72392800007947,
        "cost_ratio_ablation_to_full": 72.61216373566296,
        "full_related_accuracy": 0.9880952380952381,
        "ablation_related_accuracy": 0.9946428571428572,
        "cost_reduction_fraction": 0.9862282027066375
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
      "GATE_G not satisfied",
      "GATE_H not satisfied",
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
      "gate_g": false,
      "gate_h": false,
      "gate_i": true,
      "gate_j": false,
      "gate_k": true
    },
    "seeds": [
      963996133,
      884916416,
      1087055637,
      952935690,
      720053892
    ],
    "freeze_manifest_sha256": "2c31aa4071f874685ccaf9d68af4f8640a8972e4007f1fb328d3c51b7f4ddb83",
    "confirmation_manifest_sha256": "74b59e93a8ac010781c53f4c0ecd9a5fad320d9a881b31d244d1165ed97ab502"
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
          "mean": 0.26058253800030795,
          "median": 0.08447875012643635,
          "std": 0.3601562520969153,
          "p10": 0.020699669886380435,
          "p25": 0.02410217502620071,
          "p75": 0.34198022494092584,
          "p90": 0.9085386698832737,
          "min": 0.018198000034317374,
          "max": 1.107550999848172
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
          "mean": 0.26058253800030795,
          "median": 0.08447875012643635,
          "std": 0.3601562520969153,
          "p10": 0.020699669886380435,
          "p25": 0.02410217502620071,
          "p75": 0.34198022494092584,
          "p90": 0.9085386698832737,
          "min": 0.018198000034317374,
          "max": 1.107550999848172
        },
        "training_seconds": {
          "n": 50,
          "mean": 0.07247595799621194,
          "median": 0.04175009997561574,
          "std": 0.09372987857901216,
          "p10": 0.006532430043444039,
          "p25": 0.00960049987770617,
          "p75": 0.09077695006271824,
          "p90": 0.13475196014624116,
          "min": 0.00301540014334023,
          "max": 0.3505080002360046
        },
        "inference_seconds": {
          "n": 50,
          "mean": 0.005888678003102541,
          "median": 0.0008504498982802033,
          "std": 0.010029321270539931,
          "p10": 0.0004907700000330806,
          "p25": 0.0005704500363208354,
          "p75": 0.002512000035494566,
          "p90": 0.02460666995029897,
          "min": 0.00019609997980296612,
          "max": 0.030782599933445454
        },
        "peak_cpu_bytes": {
          "n": 50,
          "mean": 2044345548.8,
          "median": 2041296896.0,
          "std": 5901219.006431226,
          "p10": 2039324672.0,
          "p25": 2039324672.0,
          "p75": 2048939008.0,
          "p90": 2053647155.2,
          "min": 2039324672.0,
          "max": 2056667136.0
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
          "mean": 12283.08,
          "median": 10448.0,
          "std": 6965.171160825255,
          "p10": 6351.0,
          "p25": 6468.25,
          "p75": 11600.25,
          "p90": 24622.6,
          "min": 6327.0,
          "max": 27800.0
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
          "mean": 0.009977398016490042,
          "median": 0.003525050007738173,
          "std": 0.012807582413628747,
          "p10": 0.003088959911838174,
          "p25": 0.0031910999678075314,
          "p75": 0.00533572502899915,
          "p90": 0.03251062002964318,
          "min": 0.002775199944153428,
          "max": 0.048417899990454316
        },
        "wall_seconds": {
          "n": 50,
          "mean": 0.009977398016490042,
          "median": 0.003525050007738173,
          "std": 0.012807582413628747,
          "p10": 0.003088959911838174,
          "p25": 0.0031910999678075314,
          "p75": 0.00533572502899915,
          "p90": 0.03251062002964318,
          "min": 0.002775199944153428,
          "max": 0.048417899990454316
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
          "mean": 0.005591279994696378,
          "median": 0.0006212000735104084,
          "std": 0.009867732514804065,
          "p10": 0.000440530013293028,
          "p25": 0.0005199750885367393,
          "p75": 0.0021911500953137875,
          "p90": 0.023255859920755028,
          "min": 0.00016309996135532856,
          "max": 0.03825159999541938
        },
        "peak_cpu_bytes": {
          "n": 50,
          "mean": 2044372008.96,
          "median": 2041341952.0,
          "std": 5918010.457148436,
          "p10": 2039324672.0,
          "p25": 2039324672.0,
          "p75": 2048992256.0,
          "p90": 2053695488.0,
          "min": 2039324672.0,
          "max": 2056761344.0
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
          "mean": 12283.08,
          "median": 10448.0,
          "std": 6965.171160825255,
          "p10": 6351.0,
          "p25": 6468.25,
          "p75": 11600.25,
          "p90": 24622.6,
          "min": 6327.0,
          "max": 27800.0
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
          "mean": 1.0705079100281,
          "median": 1.2114191501168534,
          "std": 0.31156894712161864,
          "p10": 0.6154975299956277,
          "p25": 0.6425648999284022,
          "p75": 1.2700266751344316,
          "p90": 1.3042455000802877,
          "min": 0.5572192000690848,
          "max": 1.4702767999842763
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
          "mean": 1.0705079100281,
          "median": 1.2114191501168534,
          "std": 0.31156894712161864,
          "p10": 0.6154975299956277,
          "p25": 0.6425648999284022,
          "p75": 1.2700266751344316,
          "p90": 1.3042455000802877,
          "min": 0.5572192000690848,
          "max": 1.4702767999842763
        },
        "training_seconds": {
          "n": 50,
          "mean": 0.9843803820107132,
          "median": 1.1370868501253426,
          "std": 0.2955085877105117,
          "p10": 0.5413386599393561,
          "p25": 0.5541813751333393,
          "p75": 1.1546296247979626,
          "p90": 1.18552755007986,
          "min": 0.5261822000611573,
          "max": 1.362823599949479
        },
        "inference_seconds": {
          "n": 50,
          "mean": 0.019568034019321202,
          "median": 0.02477090002503246,
          "std": 0.012498664861132991,
          "p10": 0.0010441699996590614,
          "p25": 0.0022310498752631247,
          "p75": 0.028499175037723035,
          "p90": 0.03163772006519139,
          "min": 0.0005406001582741737,
          "max": 0.03791279997676611
        },
        "peak_cpu_bytes": {
          "n": 50,
          "mean": 2044276572.16,
          "median": 2041176064.0,
          "std": 5851547.702960991,
          "p10": 2039324672.0,
          "p25": 2039324672.0,
          "p75": 2048823296.0,
          "p90": 2053525094.4,
          "min": 2039324672.0,
          "max": 2056536064.0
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
          "p25": 922.75,
  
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
    "gate_g": false,
    "gate_h": false,
    "gate_i": true,
    "gate_j": false,
    "gate_k": true
  },
  "gate_d": {
    "satisfied": true,
    "paired_scenarios": 50,
    "distinct_seeds": 5,
    "matched_information_budget": true,
    "adaptive_cumulative_acquisition_seconds": 12.245537300594151,
    "original_cumulative_acquisition_seconds": 59.80167830106802,
    "cost_reduction_fraction": 0.7952308756462534,
    "accuracy_diff_adaptive_minus_original": {
      "n": 50,
      "mean": 0.1155,
      "median": 0.0,
      "std": 0.3185564360483803,
      "p10": -0.1275,
      "p25": 0.0,
      "p75": 0.14583333333333326,
      "p90": 0.66875,
      "min": -0.65,
      "max": 1.0
    },
    "accuracy_diff_bootstrap_ci95": {
      "n": 50,
      "mean": 0.1155,
      "ci95": [
        0.03291666666666667,
        0.2075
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
        "total_acquisition_seconds": 2.0973572996445,
        "median_acquisition_seconds": 0.018088549957610667,
        "mean_accuracy": 0.48552083333333335,
        "median_accuracy": 0.3265625,
        "paired_accuracy_diff_adaptive_minus_baseline": {
          "n": 50,
          "mean": 0.44914583333333336,
          "median": 0.5765625,
          "std": 0.3565939910668635,
          "p10": 0.0,
          "p25": 0.0,
          "p75": 0.703125,
          "p90": 0.8354166666666667,
          "min": 0.0,
          "max": 1.0
        },
        "median_storage_bytes": 882.0,
        "median_peak_cpu_bytes": 2207039488.0,
        "warm_reuse_measured_rows": 50,
        "total_warm_reuse_seconds": 0.17895530024543405,
        "median_warm_reuse_seconds": 0.0034101499477401376,
        "mean_warm_accuracy": 0.48552083333333335,
        "mean_warm_reuse_cost_included_in_cold_comparison": false
      },
      "symbolic_abstractions": {
        "n_paired": 50,
        "total_acquisition_seconds": 4.404338899301365,
        "median_acquisition_seconds": 0.05757904995698482,
        "mean_accuracy": 0.8625,
        "median_accuracy": 1.0,
        "paired_accuracy_diff_adaptive_minus_baseline": {
          "n": 50,
          "mean": 0.07216666666666667,
          "median": 0.0,
          "std": 0.16831337862462473,
          "p10": 0.0,
          "p25": 0.0,
          "p75": 0.0,
          "p90": 0.43875000000000003,
          "min": 0.0,
          "max": 0.5208333333333334
        },
        "median_storage_bytes": 2494.0,
        "median_peak_cpu_bytes": 2207039488.0,
        "warm_reuse_measured_rows": 50,
        "total_warm_reuse_seconds": 0.157224701019004,
        "median_warm_reuse_seconds": 0.003003350109793246,
        "mean_warm_accuracy": 0.8625,
        "mean_warm_reuse_cost_included_in_cold_comparison": false
      },
      "symbolic_first_fallback": {
        "n_paired": 50,
        "total_acquisition_seconds": 9.919200699776411,
        "median_acquisition_seconds": 0.06378259998746216,
        "mean_accuracy": 0.9346666666666666,
        "median_accuracy": 1.0,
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
        "median_storage_bytes": 2496.0,
        "median_peak_cpu_bytes": 2207039488.0,
        "warm_reuse_measured_rows": 50,
        "total_warm_reuse_seconds": 0.43350670067593455,
        "median_warm_reuse_seconds": 0.0032676998525857925,
        "mean_warm_accuracy": 0.9346666666666666,
        "mean_warm_reuse_cost_included_in_cold_comparison": false
      },
      "shared_monolithic_conditioned": {
        "n_paired": 50,
        "total_acquisition_seconds": 34.274772700620815,
        "median_acquisition_seconds": 0.6756407499779016,
        "mean_accuracy": 0.7938333333333334,
        "median_accuracy": 0.9624999999999999,
        "paired_accuracy_diff_adaptive_minus_baseline": {
          "n": 50,
          "mean": 0.14083333333333334,
          "median": 0.0,
          "std": 0.3400482242044215,
          "p10": -0.125,
          "p25": 0.0,
          "p75": 0.25,
          "p90": 0.75,
          "min": -0.65,
          "max": 0.9375
        },
        "median_storage_bytes": 12337.0,
        "median_peak_cpu_bytes": 2207039488.0,
        "warm_reuse_measured_rows": 50,
        "total_warm_reuse_seconds": 1.8137053011450917,
        "median_warm_reuse_seconds": 0.035160050028935075,
        "mean_warm_accuracy": 0.7938333333333334,
        "mean_warm_reuse_cost_included_in_cold_comparison": false
      },
      "monolithic_replay": {
        "n_paired": 50,
        "total_acquisition_seconds": 36.76687469962053,
        "median_acquisition_seconds": 0.6718598998850212,
        "mean_accuracy": 0.8019166666666666,
        "median_accuracy": 0.9666666666666667,
        "paired_accuracy_diff_adaptive_minus_baseline": {
          "n": 50,
          "mean": 0.13275,
          "median": 0.0,
          "std": 0.32640222749798486,
          "p10": -0.1275,
          "p25": 0.0,
          "p75": 0.24479166666666669,
          "p90": 0.66875,
          "min": -0.65,
          "max": 1.0
        },
        "median_storage_bytes": 11581.0,
        "median_peak_cpu_bytes": 2207039488.0,
        "warm_reuse_measured_rows": 50,
        "total_warm_reuse_seconds": 1.8076523002237082,
        "median_warm_reuse_seconds": 0.03473960002884269,
        "mean_warm_accuracy": 0.8019166666666666,
        "mean_warm_reuse_cost_included_in_cold_comparison": false
      },
      "conventional_modular": {
        "n_paired": 50,
        "total_acquisition_seconds": 40.24162790062837,
        "median_acquisition_seconds": 0.8059276001295075,
        "mean_accuracy": 0.8375208333333333,
        "median_accuracy": 0.8541666666666666,
        "paired_accuracy_diff_adaptive_minus_baseline": {
          "n": 50,
          "mean": 0.09714583333333333,
          "median": 0.03750000000000003,
          "std": 0.1987106801352197,
          "p10": -0.0020833333333333294,
          "p25": 0.0,
          "p75": 0.1875,
          "p90": 0.3562500000000001,
          "min": -0.65,
          "max": 0.5625
        },
        "median_storage_bytes": 12753.5,
        "median_peak_cpu_bytes": 2207039488.0,
        "warm_reuse_measured_rows": 50,
        "total_warm_reuse_seconds": 2.1516557997092605,
        "median_warm_reuse_seconds": 0.042304250062443316,
        "mean_warm_accuracy": 0.8375208333333333,
        "mean_warm_reuse_cost_included_in_cold_comparison": false
      },
      "independent_neural_matched": {
        "n_paired": 50,
        "total_acquisition_seconds": 42.20618060044944,
        "median_acquisition_seconds": 0.8357620000606403,
        "mean_accuracy": 0.7170833333333333,
        "median_accuracy": 0.8125,
        "paired_accuracy_diff_adaptive_minus_baseline": {
          "n": 50,
          "mean": 0.21758333333333332,
          "median": 0.03333333333333338,
          "std": 0.32098436015968157,
          "p10": 0.0,
          "p25": 0.0,
          "p75": 0.34375,
          "p90": 0.79375,
          "min": -0.275,
          "max": 0.9166666666666666
        },
        "median_storage_bytes": 20528.0,
        "median_peak_cpu_bytes": 2207039488.0,
        "warm_reuse_measured_rows": 50,
        "total_warm_reuse_seconds": 5.106460300507024,
        "median_warm_reuse_seconds": 0.1001838999800384,
        "mean_warm_accuracy": 0.7170833333333333,
        "mean_warm_reuse_cost_included_in_cold_comparison": false
      },
      "conventional_hybrid": {
        "n_paired": 50,
        "total_acquisition_seconds": 58.19382579927333,
        "median_acquisition_seconds": 1.3053750998806208,
        "mean_accuracy": 0.8191666666666667,
        "median_accuracy": 0.9770833333333333,
        "paired_accuracy_diff_adaptive_minus_baseline": {
          "n": 50,
          "mean": 0.1155,
          "median": 0.0,
          "std": 0.3185564360483803,
          "p10": -0.1275,
          "p25": 0.0,
          "p75": 0.14583333333333326,
          "p90": 0.66875,
          "min": -0.65,
          "max": 1.0
        },
        "median_storage_bytes": 11594.0,
        "median_peak_cpu_bytes": 2207039488.0,
        "warm_reuse_measured_rows": 50,
        "total_warm_reuse_seconds": 1.3487321995198727,
        "median_warm_reuse_seconds": 0.03409660002216697,
        "mean_warm_accuracy": 0.8191666666666667,
        "mean_warm_reuse_cost_included_in_cold_comparison": false
      },
      "original_m52_mesh": {
        "n_paired": 50,
        "total_acquisition_seconds": 59.80167830106802,
        "median_acquisition_seconds": 1.3384281500475481,
        "mean_accuracy": 0.8191666666666667,
        "median_accuracy": 0.9770833333333333,
        "paired_accuracy_diff_adaptive_minus_baseline": {
          "n": 50,
          "mean": 0.1155,
          "median": 0.0,
          "std": 0.3185564360483803,
          "p10": -0.1275,
          "p25": 0.0,
          "p75": 0.14583333333333326,
          "p90": 0.66875,
          "min": -0.65,
          "max": 1.0
        },
        "median_storage_bytes": 22065.5,
        "median_peak_cpu_bytes": 2207039488.0,
        "warm_reuse_measured_rows": 50,
        "total_warm_reuse_seconds": 1.358443200821057,
        "median_warm_reuse_seconds": 0.03369544993620366,
        "mean_warm_accuracy": 0.8191666666666667,
        "mean_warm_reuse_cost_included_in_cold_comparison": false
      },
      "adaptive_m53_mesh": {
        "n_paired": 50,
        "total_acquisition_seconds": 12.245537300594151,
        "median_acquisition_seconds": 0.0766316499793902,
        "mean_accuracy": 0.9346666666666666,
        "median_accuracy": 1.0,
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
        "median_storage_bytes": 10490.0,
        "median_peak_cpu_bytes": 2207039488.0,
        "warm_reuse_measured_rows": 50,
        "total_warm_reuse_seconds": 0.4315907994750887,
        "median_warm_reuse_seconds": 0.0036413499619811773,
        "mean_warm_accuracy": 0.9346666666666666,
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
    "successes": 2,
    "rate": 0.025,
    "wilson_95": [
      0.006882893202970648,
      0.0866443298557801
    ],
    "exact_binomial_95": [
      0.003042086164809542,
      0.08740715593059165
    ],
    "failed_runs": 0,
    "missing_observations": 0,
    "censored_experiments": 0,
    "cluster_bootstrap": null,
    "threshold_sensitivity": {
      "all_success": false,
      "wilson_lower_bound": 0.006882893202970648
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
