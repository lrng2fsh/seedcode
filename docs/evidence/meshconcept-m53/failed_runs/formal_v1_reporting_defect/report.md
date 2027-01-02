# MeshConcept M5.3 adaptive acquisition — independent report

## Decision: STOP

- GATE_C not satisfied
- GATE_E not satisfied
- GATE_G not satisfied
- GATE_H not satisfied
- GATE_J not satisfied
- both autonomous acquisition reliability and reuse benefit failed

| Gate | Result | Key metrics |
|---|---|---|
| A | PASS | {"satisfied": true, "requirements": 44, "required_requirements": 44, "all_required_covered": true, "all_negative_rejected": true} |
| B | PASS | {"satisfied": true, "status": "PASSED", "note": "requires actual learner workload executed under verified restricted context"} |
| C | PASS | cat=0.9713541666666666 num=0.958076923076923 reuse=0.9619362745098039 threshold=1.0 |
| D | PASS | cost_reduction=0.7677570441515932 acc_diff=0.07583333333333334 |
| E | FAIL | qualified=['symbolic_first_fallback'] best=symbolic_first_fallback reduction=-0.21402930200899983 frontier=['symbolic_abstractions', 'symbolic_cached', 'symbolic_first_fallback'] |
| F | PASS | n=125 acq=0.9912083333333334 ret=1.0 mixed=0.9947999999999999 |
| G | PASS | reuse_benefiting=3 neural_gain=0.785 no_abstain_promotions=10 |
| H | FAIL | promoted=80 fpr=0.025 upper5=False abstain=1.0 quarantine=True |
| I | PASS | adaptive_own=1.0 n=45 depths=[1, 3, 5, 10, 20] per_arch={'adaptive_m53_mesh': {'n': 45, 'mean_accuracy': 1.0}, 'symbolic_cached': {'n': 25, 'mean_accuracy': 0.39916666666666667}, 'symbolic_first_fallback': {'n': 25, 'mean_accuracy': 0.9741666666666667}, 'independent_neural_matched': {'n': 25, 'mean_accuracy': 0.9933333333333333}, 'original_m52_mesh': {'n': 25, 'mean_accuracy': 0.9958333333333332}} |
| J | PASS | pred=0.9857142857142858 attempts=25 success=19 rate=0.76 controls=['invalid_action', 'unexpected_change', 'unreachable_goal', 'wrong_prediction'] |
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
    "baseline_wall_seconds": 364.80285499989986,
    "policy_rows": 275,
    "adaptive_cost_reduction_vs_eager": 0.7873712614868399,
    "adaptive_vs_fixed_cost_ratio": 1.1141321441403014,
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
        "full_related_seconds": 0.45990509958937764,
        "ablation_related_seconds": 0.8112700006458908,
        "cost_ratio_ablation_to_full": 1.7639943574668477,
        "full_related_accuracy": 0.9880952380952381,
        "ablation_related_accuracy": 0.9946428571428572,
        "cost_reduction_fraction": 0.43310476262745423
      },
      "no_concept_retrieval": {
        "full_related_seconds": 0.45990509958937764,
        "ablation_related_seconds": 0.913216199958697,
        "cost_ratio_ablation_to_full": 1.9856622611361654,
        "full_related_accuracy": 0.9880952380952381,
        "ablation_related_accuracy": 0.9946428571428572,
        "cost_reduction_fraction": 0.4963896833956972
      },
      "no_related_adaptation": {
        "full_related_seconds": 0.45990509958937764,
        "ablation_related_seconds": 0.91196220042184,
        "cost_ratio_ablation_to_full": 1.9829356126646076,
        "full_related_accuracy": 0.9880952380952381,
        "ablation_related_accuracy": 0.9946428571428572,
        "cost_reduction_fraction": 0.49569719076443897
      },
      "no_compositional_reuse": {
        "full_related_seconds": 0.45990509958937764,
        "ablation_related_seconds": 0.47150529990904033,
        "cost_ratio_ablation_to_full": 1.025223030425233,
        "full_related_accuracy": 0.9880952380952381,
        "ablation_related_accuracy": 0.9880952380952381,
        "cost_reduction_fraction": 0.02460248129109155
      },
      "no_symbolic_discovery": {
        "full_related_seconds": 0.45990509958937764,
        "ablation_related_seconds": 11.506792900618166,
        "cost_ratio_ablation_to_full": 25.019928917709127,
        "full_related_accuracy": 0.9880952380952381,
        "ablation_related_accuracy": 0.8635416666666667,
        "cost_reduction_fraction": 0.9600318608702282
      },
      "no_neural_fallback": {
        "full_related_seconds": 0.45990509958937764,
        "ablation_related_seconds": 0.44925469998270273,
        "cost_ratio_ablation_to_full": 0.9768421797971276,
        "full_related_accuracy": 0.9880952380952381,
        "ablation_related_accuracy": 0.9880952380952381,
        "cost_reduction_fraction": -0.023706818441932676
      },
      "no_uncertainty_abstention": {
        "full_related_seconds": 0.45990509958937764,
        "ablation_related_seconds": 0.43262390070594847,
        "cost_ratio_ablation_to_full": 0.9406808080454273,
        "full_related_accuracy": 0.9880952380952381,
        "ablation_related_accuracy": 0.9880952380952381,
        "cost_reduction_fraction": -0.06305985138341219
      },
      "no_progressive_budget_allocation": {
        "full_related_seconds": 0.45990509958937764,
        "ablation_related_seconds": 34.08076750021428,
        "cost_ratio_ablation_to_full": 74.10391302606342,
        "full_related_accuracy": 0.9880952380952381,
        "ablation_related_accuracy": 0.9946428571428572,
        "cost_reduction_fraction": 0.9865054359592551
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
    "decision": "STOP",
    "decision_reasons": [
      "GATE_C not satisfied",
      "GATE_E not satisfied",
      "GATE_G not satisfied",
      "GATE_H not satisfied",
      "GATE_J not satisfied",
      "both autonomous acquisition reliability and reuse benefit failed"
    ],
    "gate_status": {
      "gate_a": true,
      "gate_b": true,
      "gate_c": false,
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
      781007228,
      748252041,
      1042132616,
      1035101434,
      1095030742
    ],
    "freeze_manifest_sha256": "7a5fab6f47bec6df8306517e14ad724756616e3404a194b7ad2cb599c387c20e",
    "confirmation_manifest_sha256": "f09059d270ba336cad1e9493653cc7a12917ca73c2196b8a6e318a55891f61c2"
  },
  "I": {
    "status": "COMPLETE",
    "decision": "STOP",
    "rule": "conventional_baseline_symbolic_first_fallback_equivalent_or_better",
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
          "mean": 0.26550967001356185,
          "median": 0.08026914997026324,
          "std": 0.37159620700618723,
          "p10": 0.02113610999658704,
          "p25": 0.027034400030970573,
          "p75": 0.3416331749758683,
          "p90": 1.011420070170425,
          "min": 0.01887740008533001,
          "max": 1.2083582000341266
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
          "mean": 0.26550967001356185,
          "median": 0.08026914997026324,
          "std": 0.37159620700618723,
          "p10": 0.02113610999658704,
          "p25": 0.027034400030970573,
          "p75": 0.3416331749758683,
          "p90": 1.011420070170425,
          "min": 0.01887740008533001,
          "max": 1.2083582000341266
        },
        "training_seconds": {
          "n": 50,
          "mean": 0.07216630397364497,
          "median": 0.036873949924483895,
          "std": 0.09363093706799785,
          "p10": 0.006650260044261814,
          "p25": 0.00912312517175451,
          "p75": 0.09578877489548177,
          "p90": 0.13460908003617106,
          "min": 0.0029981001280248165,
          "max": 0.35098300012759864
        },
        "inference_seconds": {
          "n": 50,
          "mean": 0.006182769997976721,
          "median": 0.0007158999796956778,
          "std": 0.010884562234526681,
          "p10": 0.0004848501179367304,
          "p25": 0.0005218750447966158,
          "p75": 0.002322424959857017,
          "p90": 0.026453350041992965,
          "min": 0.0002202000468969345,
          "max": 0.03405559994280338
        },
        "peak_cpu_bytes": {
          "n": 50,
          "mean": 2044125020.16,
          "median": 2040924160.0,
          "std": 6085026.357555269,
          "p10": 2039001088.0,
          "p25": 2039001088.0,
          "p75": 2048800768.0,
          "p90": 2053790105.6,
          "min": 2039001088.0,
          "max": 2056921088.0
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
          "mean": 12283.84,
          "median": 10444.0,
          "std": 6965.253369726746,
          "p10": 6353.0,
          "p25": 6467.25,
          "p75": 11604.0,
          "p90": 24629.6,
          "min": 6327.0,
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
          "mean": 0.010090819988399745,
          "median": 0.003746849950402975,
          "std": 0.012692857986211854,
          "p10": 0.0029483098769560456,
          "p25": 0.003253599861636758,
          "p75": 0.006427124957554042,
          "p90": 0.03473622994497418,
          "min": 0.0025273000355809927,
          "max": 0.04162120004184544
        },
        "wall_seconds": {
          "n": 50,
          "mean": 0.010090819988399745,
          "median": 0.003746849950402975,
          "std": 0.012692857986211854,
          "p10": 0.0029483098769560456,
          "p25": 0.003253599861636758,
          "p75": 0.006427124957554042,
          "p90": 0.03473622994497418,
          "min": 0.0025273000355809927,
          "max": 0.04162120004184544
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
          "mean": 0.0056368279829621315,
          "median": 0.0006325000431388617,
          "std": 0.009792004613126098,
          "p10": 0.00041872987058013685,
          "p25": 0.0004904498928226531,
          "p75": 0.0021666500833816826,
          "p90": 0.02543287994340062,
          "min": 0.0001572000328451395,
          "max": 0.030977000016719103
        },
        "peak_cpu_bytes": {
          "n": 50,
          "mean": 2044149760.0,
          "median": 2040971264.0,
          "std": 6100797.64377931,
          "p10": 2039001088.0,
          "p25": 2039001088.0,
          "p75": 2048867328.0,
          "p90": 2053834342.4,
          "min": 2039001088.0,
          "max": 2057007104.0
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
          "mean": 12283.84,
          "median": 10444.0,
          "std": 6965.253369726746,
          "p10": 6353.0,
          "p25": 6467.25,
          "p75": 11604.0,
          "p90": 24629.6,
          "min": 6327.0,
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
          "mean": 1.0853837799932808,
          "median": 1.2384665500139818,
          "std": 0.31703934399026223,
          "p10": 0.6184435200644657,
          "p25": 0.6459441249608062,
          "p75": 1.2940753999282606,
          "p90": 1.4094860200304538,
          "min": 0.5518441000021994,
          "max": 1.4406550000421703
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
          "mean": 1.0853837799932808,
          "median": 1.2384665500139818,
          "std": 0.31703934399026223,
          "p10": 0.6184435200644657,
          "p25": 0.6459441249608062,
          "p75": 1.2940753999282606,
          "p90": 1.4094860200304538,
          "min": 0.5518441000021994,
          "max": 1.4406550000421703
        },
        "training_seconds": {
          "n": 50,
          "mean": 0.9957954439939931,
          "median": 1.1396710999542847,
          "std": 0.30001236180051205,
          "p10": 0.5429499699035659,
          "p25": 0.5611766998772509,
          "p75": 1.1857627999270335,
          "p90": 1.2842952499166131,
          "min": 0.5304205999709666,
          "max": 1.3331965000834316
        },
        "inference_seconds": {
          "n": 50,
          "mean": 0.020474159992299974,
          "median": 0.024548149900510907,
          "std": 0.013619124394816343,
          "p10": 0.0011135800275951623,
          "p25": 0.0031489001121371984,
          "p75": 0.028707024990580976,
          "p90": 0.03530104001984,
          "min": 0.0005654001142829657,
          "max": 0.055622699903324246
        },
        "peak_cpu_bytes": {
          "n": 50,
          "mean": 2044051292.16,
          "median": 2040807424.0,
          "std": 6032401.94596716,
          "p10": 2039001088.0,
          "p25": 2039001088.0,
          "p75": 2048697344.0,
          "p90": 2053653299.2,
          "min": 2039001088.0,
          "max": 2056769536.0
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
    "gate_h": false,
    "gate_i": true,
    "gate_j": true,
    "gate_k": true
  },
  "gate_d": {
    "satisfied": true,
    "paired_scenarios": 50,
    "distinct_seeds": 5,
    "matched_information_budget": true,
    "adaptive_cumulative_acquisition_seconds": 13.275483500678092,
    "original_cumulative_acquisition_seconds": 57.1620501994621,
    "cost_reduction_fraction": 0.7677570441515932,
    "accuracy_diff_adaptive_minus_original": {
      "n": 50,
      "mean": 0.07583333333333334,
      "median": 0.0,
      "std": 0.2149230972059193,
      "p10": -0.10249999999999997,
      "p25": 0.0,
      "p75": 0.09895833333333331,
      "p90": 0.4270833333333334,
      "min": -0.25,
      "max": 0.625
    },
    "accuracy_diff_bootstrap_ci95": {
      "n": 50,
      "mean": 0.07583333333333334,
      "ci95": [
        0.0203125,
        0.13624999999999998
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
        "total_acquisition_seconds": 2.184884799644351,
        "median_acquisition_seconds": 0.025350249954499304,
        "mean_accuracy": 0.5160625,
        "median_accuracy": 0.375,
        "paired_accuracy_diff_adaptive_minus_baseline": {
          "n": 50,
          "mean": 0.4334375,
          "median": 0.5182291666666667,
          "std": 0.34963172095147943,
          "p10": 0.0,
          "p25": 0.0,
          "p75": 0.696875,
          "p90": 0.85625,
          "min": 0.0,
          "max": 0.9583333333333333
        },
        "median_storage_bytes": 887.0,
        "median_peak_cpu_bytes": 2040397824.0,
        "warm_reuse_measured_rows": 50,
        "total_warm_reuse_seconds": 0.180220301495865,
        "median_warm_reuse_seconds": 0.003410400007851422,
        "mean_warm_accuracy": 0.5160625,
        "mean_warm_reuse_cost_included_in_cold_comparison": false
      },
      "symbolic_abstractions": {
        "n_paired": 50,
        "total_acquisition_seconds": 4.60767580056563,
        "median_acquisition_seconds": 0.054068799945525825,
        "mean_accuracy": 0.8649166666666666,
        "median_accuracy": 0.9583333333333334,
        "paired_accuracy_diff_adaptive_minus_baseline": {
          "n": 50,
          "mean": 0.08458333333333334,
          "median": 0.0,
          "std": 0.18773558518115488,
          "p10": 0.0,
          "p25": 0.0,
          "p75": 0.0,
          "p90": 0.35458333333333336,
          "min": 0.0,
          "max": 0.825
        },
        "median_storage_bytes": 2375.0,
        "median_peak_cpu_bytes": 2040434688.0,
        "warm_reuse_measured_rows": 50,
        "total_warm_reuse_seconds": 0.1601468010339886,
        "median_warm_reuse_seconds": 0.003018300049006939,
        "mean_warm_accuracy": 0.8649166666666666,
        "mean_warm_reuse_cost_included_in_cold_comparison": false
      },
      "symbolic_first_fallback": {
        "n_paired": 50,
        "total_acquisition_seconds": 10.935060198884457,
        "median_acquisition_seconds": 0.09693804988637567,
        "mean_accuracy": 0.9536666666666666,
        "median_accuracy": 0.9791666666666666,
        "paired_accuracy_diff_adaptive_minus_baseline": {
          "n": 50,
          "mean": -0.0041666666666666675,
          "median": 0.0,
          "std": 0.029462782549439483,
          "p10": 0.0,
          "p25": 0.0,
          "p75": 0.0,
          "p90": 0.0,
          "min": -0.20833333333333337,
          "max": 0.0
        },
        "median_storage_bytes": 2482.5,
        "median_peak_cpu_bytes": 2040492032.0,
        "warm_reuse_measured_rows": 50,
        "total_warm_reuse_seconds": 0.5096433009020984,
        "median_warm_reuse_seconds": 0.0030562998726963997,
        "mean_warm_accuracy": 0.9536666666666666,
        "mean_warm_reuse_cost_included_in_cold_comparison": false
      },
      "shared_monolithic_conditioned": {
        "n_paired": 50,
        "total_acquisition_seconds": 32.52029020059854,
        "median_acquisition_seconds": 0.6303564499830827,
        "mean_accuracy": 0.8370000000000001,
        "median_accuracy": 0.975,
        "paired_accuracy_diff_adaptive_minus_baseline": {
          "n": 50,
          "mean": 0.1125,
          "median": 0.0,
          "std": 0.24076194493694097,
          "p10": -0.10249999999999997,
          "p25": -0.015625000000000028,
          "p75": 0.3125,
          "p90": 0.4250000000000001,
          "min": -0.25,
          "max": 0.7291666666666667
        },
        "median_storage_bytes": 12325.0,
        "median_peak_cpu_bytes": 2040553472.0,
        "warm_reuse_measured_rows": 50,
        "total_warm_reuse_seconds": 1.863514999160543,
        "median_warm_reuse_seconds": 0.034985249978490174,
        "mean_warm_accuracy": 0.8370000000000001,
        "mean_warm_reuse_cost_included_in_cold_comparison": false
      },
      "monolithic_replay": {
        "n_paired": 50,
        "total_acquisition_seconds": 31.790341600077227,
        "median_acquisition_seconds": 0.6210757500957698,
        "mean_accuracy": 0.8169166666666666,
        "median_accuracy": 0.9770833333333333,
        "paired_accuracy_diff_adaptive_minus_baseline": {
          "n": 50,
          "mean": 0.13258333333333333,
          "median": 0.0,
          "std": 0.28160204409531925,
          "p10": -0.10249999999999997,
          "p25": 0.0,
          "p75": 0.31770833333333326,
          "p90": 0.5270833333333333,
          "min": -0.25,
          "max": 0.9166666666666666
        },
        "median_storage_bytes": 11569.0,
        "median_peak_cpu_bytes": 2040623104.0,
        "warm_reuse_measured_rows": 50,
        "total_warm_reuse_seconds": 1.7779966997914016,
        "median_warm_reuse_seconds": 0.034763150033541024,
        "mean_warm_accuracy": 0.8169166666666666,
        "mean_warm_reuse_cost_included_in_cold_comparison": false
      },
      "conventional_modular": {
        "n_paired": 50,
        "total_acquisition_seconds": 37.952363399323076,
        "median_acquisition_seconds": 0.7504300499567762,
        "mean_accuracy": 0.8446875,
        "median_accuracy": 0.9,
        "paired_accuracy_diff_adaptive_minus_baseline": {
          "n": 50,
          "mean": 0.10481249999999999,
          "median": 0.025000000000000022,
          "std": 0.144846162296421,
          "p10": -0.004999999999999984,
          "p25": 0.0,
          "p75": 0.20312500000000003,
          "p90": 0.29583333333333334,
          "min": -0.078125,
          "max": 0.47916666666666663
        },
        "median_storage_bytes": 12727.0,
        "median_peak_cpu_bytes": 2040676352.0,
        "warm_reuse_measured_rows": 50,
        "total_warm_reuse_seconds": 2.17023070063442,
        "median_warm_reuse_seconds": 0.041506500099785626,
        "mean_warm_accuracy": 0.8446875,
        "mean_warm_reuse_cost_included_in_cold_comparison": false
      },
      "independent_neural_matched": {
        "n_paired": 50,
        "total_acquisition_seconds": 40.73837950034067,
        "median_acquisition_seconds": 0.7930666499305516,
        "mean_accuracy": 0.7390000000000001,
        "median_accuracy": 0.8374999999999999,
        "paired_accuracy_diff_adaptive_minus_baseline": {
          "n": 50,
          "mean": 0.21050000000000002,
          "median": 0.11250000000000004,
          "std": 0.2755911273220108,
          "p10": -0.0625,
          "p25": 0.0,
          "p75": 0.428125,
          "p90": 0.5645833333333333,
          "min": -0.20833333333333337,
          "max": 0.8541666666666666
        },
        "median_storage_bytes": 20492.0,
        "median_peak_cpu_bytes": 2040748032.0,
        "warm_reuse_measured_rows": 50,
        "total_warm_reuse_seconds": 4.932065399829298,
        "median_warm_reuse_seconds": 0.09411854995414615,
        "mean_warm_accuracy": 0.7390000000000001,
        "mean_warm_reuse_cost_included_in_cold_comparison": false
      },
      "conventional_hybrid": {
        "n_paired": 50,
        "total_acquisition_seconds": 54.26918899966404,
        "median_acquisition_seconds": 1.2384665500139818,
        "mean_accuracy": 0.8736666666666666,
        "median_accuracy": 1.0,
        "paired_accuracy_diff_adaptive_minus_baseline": {
          "n": 50,
          "mean": 0.07583333333333334,
          "median": 0.0,
          "std": 0.2149230972059193,
          "p10": -0.10249999999999997,
          "p25": 0.0,
          "p75": 0.09895833333333331,
          "p90": 0.4270833333333334,
          "min": -0.25,
          "max": 0.625
        },
        "median_storage_bytes": 12269.0,
        "median_peak_cpu_bytes": 2040807424.0,
        "warm_reuse_measured_rows": 50,
        "total_warm_reuse_seconds": 1.3401492005214095,
        "median_warm_reuse_seconds": 0.03331789991352707,
        "mean_warm_accuracy": 0.8736666666666666,
        "mean_warm_reuse_cost_included_in_cold_comparison": false
      },
      "original_m52_mesh": {
        "n_paired": 50,
        "total_acquisition_seconds": 57.1620501994621,
        "median_acquisition_seconds": 1.258898749947548,
        "mean_accuracy": 0.8736666666666666,
        "median_accuracy": 1.0,
        "paired_accuracy_diff_adaptive_minus_baseline": {
          "n": 50,
          "mean": 0.07583333333333334,
          "median": 0.0,
          "std": 0.2149230972059193,
          "p10": -0.10249999999999997,
          "p25": 0.0,
          "p75": 0.09895833333333331,
          "p90": 0.4270833333333334,
          "min": -0.25,
          "max": 0.625
        },
        "median_storage_bytes": 22112.5,
        "median_peak_cpu_bytes": 2040838144.0,
        "warm_reuse_measured_rows": 50,
        "total_warm_reuse_seconds": 1.3519066993612796,
        "median_warm_reuse_seconds": 0.034066550084389746,
        "mean_warm_accuracy": 0.8736666666666666,
        "mean_warm_reuse_cost_included_in_cold_comparison": false
      },
      "adaptive_m53_mesh": {
        "n_paired": 50,
        "total_acquisition_seconds": 13.275483500678092,
        "median_acquisition_seconds": 0.08026914997026324,
        "mean_accuracy": 0.9495,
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
        "median_storage_bytes": 10444.0,
        "median_peak_cpu_bytes": 2040924160.0,
        "warm_reuse_measured_rows": 50,
        "total_warm_reuse_seconds": 0.5045409994199872,
        "median_warm_reuse_seconds": 0.003746849950402975,
        "mean_warm_accuracy": 0.9495,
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
