# MeshConcept M5.3 adaptive acquisition — independent report

## Decision: PIVOT

- Decision source: post_freeze_confirmation
- Decision rule: conventional_baseline_symbolic_first_fallback_equivalent_or_better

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
    "requirements_all_rejected": 44
  },
  "B": {
    "status": "PASSED",
    "actual_workload_accuracy": 0.9375
  },
  "C": {
    "status": "COMPLETE",
    "acquisition_rows": 120,
    "promotion_rows": 111,
    "promoted": 80,
    "false_promotions": 2
  },
  "D": {
    "status": "COMPLETE",
    "baseline_rows": 1000,
    "policy_rows": 275,
    "adaptive_cost_reduction_vs_eager": 0.8137931056316567
  },
  "E": {
    "status": "COMPLETE",
    "continual_rows": 125,
    "ablation_rows": 495,
    "composition_rows": 145
  },
  "F": {
    "status": "COMPLETE",
    "external_rows": 90,
    "historical_errors": []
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
          "mean": 0.244910746011883,
          "median": 0.0766316499793902,
          "std": 0.357426163449428,
          "p10": 0.021776360087096693,
          "p25": 0.02904935012338683,
          "p75": 0.29446174995973706,
          "p90": 0.9531988499453291,
          "min": 0.018787499982863665,
          "max": 1.1538849000353366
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
          "mean": 0.244910746011883,
          "median": 0.0766316499793902,
          "std": 0.357426163449428,
          "p10": 0.021776360087096693,
          "p25": 0.02904935012338683,
          "p75": 0.29446174995973706,
          "p90": 0.9531988499453291,
          "min": 0.018787499982863665,
          "max": 1.1538849000353366
        },
        "training_seconds": {
          "n": 50,
          "mean": 0.0714074160112068,
          "median": 0.03972974990028888,
          "std": 0.10121885540078793,
          "p10": 0.00676788000855595,
          "p25": 0.010007575037889183,
          "p75": 0.07673850009450689,
          "p90": 0.13712519013788582,
          "min": 0.0030606999062001705,
          "max": 0.3807167001068592
        },
        "inference_seconds": {
          "n": 50,
          "mean": 0.005223381980322302,
          "median": 0.0008302000351250172,
          "std": 0.009925385970594773,
          "p10": 0.0004674398573115469,
          "p25": 0.0005501250270754099,
          "p75": 0.0020923249539919198,
          "p90": 0.025170810054987672,
          "min": 0.00022529996931552887,
          "max": 0.03259499999694526
        },
        "peak_cpu_bytes": {
          "n": 50,
          "mean": 2207039488.0,
          "median": 2207039488.0,
          "std": 0.0,
          "p10": 2207039488.0,
          "p25": 2207039488.0,
          "p75": 2207039488.0,
          "p90": 2207039488.0,
          "min": 2207039488.0,
          "max": 2207039488.0
        },
        "peak_gpu_bytes": {
          "n": 50,
          "mean": 17220874.24,
          "median": 17039360.0,
          "std": 420149.0898782148,
          "p10": 17039360.0,
          "p25": 17039360.0,
          "p75": 17039360.0,
          "p90": 18161459.2,
          "min": 17039360.0,
          "max": 18182656.0
        },
        "storage_bytes": {
          "n": 50,
          "mean": 12158.44,
          "median": 10490.0,
          "std": 6795.415760162831,
          "p10": 6347.8,
          "p25": 6469.75,
          "p75": 12680.0,
          "p90": 24916.900000000005,
          "min": 6324.0,
          "max": 27659.0
        },
        "active_parameters": {
          "n": 50,
          "mean": 340.46,
          "median": 0.0,
          "std": 794.6252154703024,
          "p10": 0.0,
          "p25": 0.0,
          "p75": 0.0,
          "p90": 1853.3000000000006,
          "min": 0.0,
          "max": 2324.0
        },
        "total_parameters": {
          "n": 50,
          "mean": 340.46,
          "median": 0.0,
          "std": 794.6252154703024,
          "p10": 0.0,
          "p25": 0.0,
          "p75": 0.0,
          "p90": 1853.3000000000006,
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
          "mean": 51.2,
          "median": 0.0,
          "std": 118.50497277088658,
          "p10": 0.0,
          "p25": 0.0,
          "p75": 0.0,
          "p90": 320.0,
          "min": 0.0,
          "max": 320.0
        },
        "estimated_flops": {
          "n": 50,
          "mean": 20917867.44,
          "median": 6.0,
          "std": 48821771.03501994,
          "p10": 6.0,
          "p25": 6.0,
          "p75": 6.0,
          "p90": 113866752.00000004,
          "min": 6.0,
          "max": 142786560.0
        },
        "accuracy": {
          "n": 50,
          "mean": 0.9346666666666666,
          "median": 1.0,
          "std": 0.11832950075234544,
          "p10": 0.8475,
          "p25": 0.8968750000000001,
          "p75": 1.0,
          "p90": 1.0,
          "min": 0.35,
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
          "mean": 0.008631815989501775,
          "median": 0.0036413499619811773,
          "std": 0.011252454726276886,
          "p10": 0.003119969996623695,
          "p25": 0.0033086001058109105,
          "p75": 0.005001074925530702,
          "p90": 0.03198783008847386,
          "min": 0.002771100029349327,
          "max": 0.039040799951180816
        },
        "wall_seconds": {
          "n": 50,
          "mean": 0.008631815989501775,
          "median": 0.0036413499619811773,
          "std": 0.011252454726276886,
          "p10": 0.003119969996623695,
          "p25": 0.0033086001058109105,
          "p75": 0.005001074925530702,
          "p90": 0.03198783008847386,
          "min": 0.002771100029349327,
          "max": 0.039040799951180816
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
          "mean": 0.004577872012741863,
          "median": 0.0006188499974086881,
          "std": 0.0087845388582078,
          "p10": 0.0004755599424242974,
          "p25": 0.0005260750185698271,
          "p75": 0.0018787250737659633,
          "p90": 0.02323272014036775,
          "min": 0.00016489997506141663,
          "max": 0.027669599978253245
        },
        "peak_cpu_bytes": {
          "n": 50,
          "mean": 2207039488.0,
          "median": 2207039488.0,
          "std": 0.0,
          "p10": 2207039488.0,
          "p25": 2207039488.0,
          "p75": 2207039488.0,
          "p90": 2207039488.0,
          "min": 2207039488.0,
          "max": 2207039488.0
        },
        "peak_gpu_bytes": {
          "n": 50,
          "mean": 17212416.0,
          "median": 17039360.0,
          "std": 400548.61108031234,
          "p10": 17039360.0,
          "p25": 17039360.0,
          "p75": 17039360.0,
          "p90": 18117734.4,
          "min": 17039360.0,
          "max": 18123264.0
        },
        "storage_bytes": {
          "n": 50,
          "mean": 12158.44,
          "median": 10490.0,
          "std": 6795.415760162831,
          "p10": 6347.8,
          "p25": 6469.75,
          "p75": 12680.0,
          "p90": 24916.900000000005,
          "min": 6324.0,
          "max": 27659.0
        },
        "active_parameters": {
          "n": 50,
          "mean": 340.46,
          "median": 0.0,
          "std": 794.6252154703024,
          "p10": 0.0,
          "p25": 0.0,
          "p75": 0.0,
          "p90": 1853.3000000000006,
          "min": 0.0,
          "max": 2324.0
        },
        "total_parameters": {
          "n": 50,
          "mean": 340.46,
          "median": 0.0,
          "std": 794.6252154703024,
          "p10": 0.0,
          "p25": 0.0,
          "p75": 0.0,
          "p90": 1853.3000000000006,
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
          "mean": 2047.8,
          "median": 6.0,
          "std": 4765.547825972651,
          "p10": 6.0,
          "p25": 6.0,
          "p75": 6.0,
          "p90": 11119.800000000005,
          "min": 6.0,
          "max": 13944.0
        },
        "accuracy": {
          "n": 50,
          "mean": 0.9346666666666666,
          "median": 1.0,
          "std": 0.11832950075234544,
          "p10": 0.8475,
          "p25": 0.8968750000000001,
          "p75": 1.0,
          "p90": 1.0,
          "min": 0.35,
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
          "mean": 1.1638765159854665,
          "median": 1.3053750998806208,
          "std": 0.3334377231889141,
          "p10": 0.6676028599962592,
          "p25": 0.7023147250874899,
          "p75": 1.3744863499887288,
          "p90": 1.5313602898269891,
          "min": 0.5941908999811858,
          "max": 1.6312978998757899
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
          "mean": 1.1638765159854665,
          "median": 1.3053750998806208,
          "std": 0.3334377231889141,
          "p10": 0.6676028599962592,
          "p25": 0.7023147250874899,
          "p75": 1.3744863499887288,
          "p90": 1.5313602898269891,
          "min": 0.5941908999811858,
          "max": 1.6312978998757899
        },
        "training_seconds": {
          "n": 50,
          "mean": 1.0739371559862048,
          "median": 1.2161920501384884,
          "std": 0.31589902695255173,
          "p10": 0.5945278899278492,
          "p25": 0.6275798249989748,
          "p75": 1.2527308750431985,
          "p90": 1.423123939963989,
          "min": 0.5788471000269055,
          "max": 1.490408199839294
        },
        "inference_seconds": {
          "n": 50,
          "mean": 0.01978403000626713,
          "median": 0.02493290009442717,
          "std": 0.013316519718849701,
          "p10": 0.0007264000596478581,
          "p25": 0.002418024989310652,
          "p75": 0.029341650079004467,
          "p90": 0.03330683007370681,
          "min": 0.0005188998766243458,
          "max": 0.04538289993070066
        },
        "peak_cpu_bytes": {
          "n": 50,
          "mean": 2207039488.0,
          "median": 2207039488.0,
          "std": 0.0,
          "p10": 2207039488.0,
          "p25": 2207039488.0,
          "p75": 2207039488.0,
          "p90": 2207039488.0,
          "min": 2207039488.0,
          "max": 2207039488.0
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
          "mean": 8765.38,
          "median": 11594.0,
          "std": 5538.765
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
