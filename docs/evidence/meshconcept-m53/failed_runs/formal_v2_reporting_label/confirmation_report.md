# MeshConcept M5.3 adaptive acquisition — independent report

## Decision: PIVOT

- Decision source: UNKNOWN
- Decision rule: conventional_baseline_symbolic_first_fallback_equivalent_or_better

- GATE_E not satisfied
- GATE_J not satisfied
- accuracy-qualified conventional baseline symbolic_first_fallback matches or beats adaptive MeshConcept total acquisition cost

Gate table scope: **development evidence**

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
    "false_promotions": 0
  },
  "D": {
    "status": "COMPLETE",
    "baseline_rows": 1000,
    "policy_rows": 275,
    "adaptive_cost_reduction_vs_eager": 0.7620091650833133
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
          "mean": 0.2980942380009219,
          "median": 0.07936205004807562,
          "std": 0.42023820501995335,
          "p10": 0.021134929987601934,
          "p25": 0.027077950013335794,
          "p75": 0.42601882497547194,
          "p90": 1.051218279916793,
          "min": 0.019213999854400754,
          "max": 1.3402183998841792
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
          "mean": 0.2980942380009219,
          "median": 0.07936205004807562,
          "std": 0.42023820501995335,
          "p10": 0.021134929987601934,
          "p25": 0.027077950013335794,
          "p75": 0.42601882497547194,
          "p90": 1.051218279916793,
          "min": 0.019213999854400754,
          "max": 1.3402183998841792
        },
        "training_seconds": {
          "n": 50,
          "mean": 0.07785702395252883,
          "median": 0.047713549924083054,
          "std": 0.11015849165148604,
          "p10": 0.006372690084390343,
          "p25": 0.009508275019470602,
          "p75": 0.07740930008003488,
          "p90": 0.14911203987430802,
          "min": 0.0029730999376624823,
          "max": 0.4409591997973621
        },
        "inference_seconds": {
          "n": 50,
          "mean": 0.006388887991197407,
          "median": 0.0009021000005304813,
          "std": 0.01099130838521679,
          "p10": 0.00047473011072725064,
          "p25": 0.0005688499077223241,
          "p75": 0.0027048500487580895,
          "p90": 0.027420420036651193,
          "min": 0.00021289987489581108,
          "max": 0.036569799995049834
        },
        "peak_cpu_bytes": {
          "n": 50,
          "mean": 2207350784.0,
          "median": 2207350784.0,
          "std": 0.0,
          "p10": 2207350784.0,
          "p25": 2207350784.0,
          "p75": 2207350784.0,
          "p90": 2207350784.0,
          "min": 2207350784.0,
          "max": 2207350784.0
        },
        "peak_gpu_bytes": {
          "n": 50,
          "mean": 17265664.0,
          "median": 17039360.0,
          "std": 457234.0718141585,
          "p10": 17039360.0,
          "p25": 17039360.0,
          "p75": 17039360.0,
          "p90": 18161459.2,
          "min": 17039360.0,
          "max": 18182656.0
        },
        "storage_bytes": {
          "n": 50,
          "mean": 12622.96,
          "median": 10458.5,
          "std": 7200.163492928335,
          "p10": 6352.8,
          "p25": 6466.75,
          "p75": 12370.25,
          "p90": 24930.400000000005,
          "min": 6323.0,
          "max": 27831.0
        },
        "active_parameters": {
          "n": 50,
          "mean": 412.5,
          "median": 0.0,
          "std": 841.7071149437545,
          "p10": 0.0,
          "p25": 0.0,
          "p75": 0.0,
          "p90": 1853.3000000000006,
          "min": 0.0,
          "max": 2324.0
        },
        "total_parameters": {
          "n": 50,
          "mean": 412.5,
          "median": 0.0,
          "std": 841.7071149437545,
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
          "mean": 64.0,
          "median": 0.0,
          "std": 129.29952570268298,
          "p10": 0.0,
          "p25": 0.0,
          "p75": 0.0,
          "p90": 320.0,
          "min": 0.0,
          "max": 320.0
        },
        "estimated_flops": {
          "n": 50,
          "mean": 25344004.8,
          "median": 6.0,
          "std": 51714482.74177469,
          "p10": 6.0,
          "p25": 6.0,
          "p75": 6.0,
          "p90": 113866752.00000004,
          "min": 6.0,
          "max": 142786560.0
        },
        "accuracy": {
          "n": 50,
          "mean": 0.9508125,
          "median": 0.9791666666666666,
          "std": 0.058488500048272954,
          "p10": 0.8725,
          "p25": 0.9041666666666667,
          "p75": 1.0,
          "p90": 1.0,
          "min": 0.8125,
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
          "mean": 0.010975305996835232,
          "median": 0.003812149981968105,
          "std": 0.014405248661807583,
          "p10": 0.003064249875023961,
          "p25": 0.003216350101865828,
          "p75": 0.0071408250369131565,
          "p90": 0.03467324001248927,
          "min": 0.002760399831458926,
          "max": 0.05057580000720918
        },
        "wall_seconds": {
          "n": 50,
          "mean": 0.010975305996835232,
          "median": 0.003812149981968105,
          "std": 0.014405248661807583,
          "p10": 0.003064249875023961,
          "p25": 0.003216350101865828,
          "p75": 0.0071408250369131565,
          "p90": 0.03467324001248927,
          "min": 0.002760399831458926,
          "max": 0.05057580000720918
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
          "mean": 0.006319488012231886,
          "median": 0.0006317499792203307,
          "std": 0.011305317658922974,
          "p10": 0.0004107601242139936,
          "p25": 0.0004994501359760761,
          "p75": 0.0026056250790134072,
          "p90": 0.024131199880503124,
          "min": 0.00015989993698894978,
          "max": 0.03816019999794662
        },
        "peak_cpu_bytes": {
          "n": 50,
          "mean": 2207350784.0,
          "median": 2207350784.0,
          "std": 0.0,
          "p10": 2207350784.0,
          "p25": 2207350784.0,
          "p75": 2207350784.0,
          "p90": 2207350784.0,
          "min": 2207350784.0,
          "max": 2207350784.0
        },
        "peak_gpu_bytes": {
          "n": 50,
          "mean": 17255526.4,
          "median": 17039360.0,
          "std": 436724.283021044,
          "p10": 17039360.0,
          "p25": 17039360.0,
          "p75": 17039360.0,
          "p90": 18117734.4,
          "min": 17039360.0,
          "max": 18123264.0
        },
        "storage_bytes": {
          "n": 50,
          "mean": 12622.96,
          "median": 10458.5,
          "std": 7200.163492928335,
          "p10": 6352.8,
          "p25": 6466.75,
          "p75": 12370.25,
          "p90": 24930.400000000005,
          "min": 6323.0,
          "max": 27831.0
        },
        "active_parameters": {
          "n": 50,
          "mean": 412.5,
          "median": 0.0,
          "std": 841.7071149437545,
          "p10": 0.0,
          "p25": 0.0,
          "p75": 0.0,
          "p90": 1853.3000000000006,
          "min": 0.0,
          "max": 2324.0
        },
        "total_parameters": {
          "n": 50,
          "mean": 412.5,
          "median": 0.0,
          "std": 841.7071149437545,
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
          "mean": 2479.8,
          "median": 6.0,
          "std": 5047.84233153945,
          "p10": 6.0,
          "p25": 6.0,
          "p75": 6.0,
          "p90": 11119.800000000005,
          "min": 6.0,
          "max": 13944.0
        },
        "accuracy": {
          "n": 50,
          "mean": 0.9508125,
          "median": 0.9791666666666666,
          "std": 0.058488500048272954,
          "p10": 0.8725,
          "p25": 0.9041666666666667,
          "p75": 1.0,
          "p90": 1.0,
          "min": 0.8125,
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
          "mean": 1.1516524839820341,
          "median": 1.24830400000792,
          "std": 0.3504354708721369,
          "p10": 0.6426367000909522,
          "p25": 0.734354050073307,
          "p75": 1.4178041499690153,
          "p90": 1.5152524598874153,
          "min": 0.582111099967733,
          "max": 1.7647136999294162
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
          "mean": 1.1516524839820341,
          "median": 1.24830400000792,
          "std": 0.3504354708721369,
          "p10": 0.6426367000909522,
          "p25": 0.734354050073307,
          "p75": 1.4178041499690153,
          "p90": 1.5152524598874153,
          "min": 0.582111099967733,
          "max": 1.7647136999294162
        },
        "training_seconds": {
          "n": 50,
          "mean": 1.0576247600093485,
          "median": 1.145789650036022,
          "std": 0.33367561537346213,
          "p10": 0.5668835498858243,
          "p25": 0.631740549870301,
          "p75": 1.315506000071764,
          "p90": 1.4075396299129352,
          "min": 0.5363525003194809,
          "max": 1.6415654001757503
        },
        "inference_seconds": {
          "n": 50,
          "mean": 0.021053621997125446,
          "median": 0.02535790007095784,
          "std": 0.013693164308578806,
          "p10": 0.0008724699262529611,
          "p25": 0.0025560249923728406,
          "p75": 0.030826000031083822,
          "p90": 0.034505699994042516,
          "min": 0.0005449999589473009,
          "max": 0.047687599901109934
        },
        "peak_cpu_bytes": {
          "n": 50,
          "mean": 2207350784.0,
          "median": 2207350784.0,
          "std": 0.0,
          "p10": 2207350784.0,
          "p25": 2207350784.0,
          "p75": 2207350784.0,
          "p90": 2207350784.0,
          "min": 2207350784.0,
          "max": 2207350784.0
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
          "mean": 9001.18,
          "median": 11594.0,
         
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
