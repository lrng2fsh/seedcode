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
| C | FAIL | cat=0.9770833333333334 num=0.9387179487179487 reuse=0.9437254901960784 threshold=0.96 |
| D | PASS | cost_reduction=0.7624008085555898 acc_diff=0.11433333333333334 |
| E | FAIL | qualified=['symbolic_first_fallback'] best=symbolic_first_fallback reduction=-0.2671855271211565 frontier=['symbolic_abstractions', 'symbolic_cached', 'symbolic_first_fallback'] |
| F | PASS | n=125 acq=0.994125 ret=1.0 mixed=0.9972000000000001 |
| G | FAIL | reuse_benefiting=2 neural_gain=0.635 no_abstain_promotions=10 |
| H | FAIL | promoted=79 fpr=0.02531645569620253 upper5=False abstain=1.0 quarantine=True |
| I | PASS | adaptive_own=1.0 n=45 depths=[1, 3, 5, 10, 20] per_arch={'adaptive_m53_mesh': {'n': 45, 'mean_accuracy': 1.0}, 'symbolic_cached': {'n': 25, 'mean_accuracy': 0.8491666666666667}, 'symbolic_first_fallback': {'n': 25, 'mean_accuracy': 1.0}, 'independent_neural_matched': {'n': 25, 'mean_accuracy': 1.0}, 'original_m52_mesh': {'n': 25, 'mean_accuracy': 1.0}} |
| J | FAIL | pred=0.9464285714285714 attempts=25 success=14 rate=0.56 controls=['invalid_action', 'unexpected_change', 'unreachable_goal', 'wrong_prediction'] |
| K | PASS | status=PASSED hist=True neural=True retention=True |

## Stage outcomes

```json
{}
```

## Resource summary

```json
{
  "by_architecture": {
    "adaptive_m53_mesh": {
      "cold": {
        "acquisition_seconds": {
          "n": 50,
          "mean": 0.2700080880103633,
          "median": 0.07735350006259978,
          "std": 0.38349678652387215,
          "p10": 0.02097341986373067,
          "p25": 0.022602074954193085,
          "p75": 0.36764890007907525,
          "p90": 0.9204040599754082,
          "min": 0.018268699990585446,
          "max": 1.4313805000856519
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
          "mean": 0.2700080880103633,
          "median": 0.07735350006259978,
          "std": 0.38349678652387215,
          "p10": 0.02097341986373067,
          "p25": 0.022602074954193085,
          "p75": 0.36764890007907525,
          "p90": 0.9204040599754082,
          "min": 0.018268699990585446,
          "max": 1.4313805000856519
        },
        "training_seconds": {
          "n": 50,
          "mean": 0.07265805996954441,
          "median": 0.04981215007137507,
          "std": 0.10394070181679876,
          "p10": 0.00658845000434667,
          "p25": 0.008655450015794486,
          "p75": 0.07344969996483997,
          "p90": 0.14070355009753285,
          "min": 0.0030320000369101763,
          "max": 0.4236707000527531
        },
        "inference_seconds": {
          "n": 50,
          "mean": 0.005563883986324072,
          "median": 0.0007510499563068151,
          "std": 0.009975957297799749,
          "p10": 0.0003463798901066184,
          "p25": 0.0005403000395745039,
          "p75": 0.0025445499341003597,
          "p90": 0.024847830063663423,
          "min": 0.0001479999627918005,
          "max": 0.03128229989670217
        },
        "peak_cpu_bytes": {
          "n": 50,
          "mean": 2207195136.0,
          "median": 2207195136.0,
          "std": 0.0,
          "p10": 2207195136.0,
          "p25": 2207195136.0,
          "p75": 2207195136.0,
          "p90": 2207195136.0,
          "min": 2207195136.0,
          "max": 2207195136.0
        },
        "peak_gpu_bytes": {
          "n": 50,
          "mean": 17264640.0,
          "median": 17039360.0,
          "std": 455195.50854640064,
          "p10": 17039360.0,
          "p25": 17039360.0,
          "p75": 17039360.0,
          "p90": 18159411.2,
          "min": 17039360.0,
          "max": 18182656.0
        },
        "storage_bytes": {
          "n": 50,
          "mean": 12239.58,
          "median": 10451.0,
          "std": 6736.787577237115,
          "p10": 6355.0,
          "p25": 6465.75,
          "p75": 13432.75,
          "p90": 24632.2,
          "min": 6327.0,
          "max": 27760.0
        },
        "active_parameters": {
          "n": 50,
          "mean": 337.28,
          "median": 0.0,
          "std": 769.6131294225638,
          "p10": 0.0,
          "p25": 0.0,
          "p75": 0.0,
          "p90": 1801.0,
          "min": 0.0,
          "max": 2324.0
        },
        "total_parameters": {
          "n": 50,
          "mean": 337.28,
          "median": 0.0,
          "std": 769.6131294225638,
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
          "mean": 62.0,
          "median": 0.0,
          "std": 132.55726525328052,
          "p10": 0.0,
          "p25": 0.0,
          "p75": 0.0,
          "p90": 320.0,
          "min": 0.0,
          "max": 480.0
        },
        "estimated_flops": {
          "n": 50,
          "mean": 20360913.6,
          "median": 6.0,
          "std": 47341140.14499202,
          "p10": 6.0,
          "p25": 6.0,
          "p75": 6.0,
          "p90": 110653440.0,
          "min": 6.0,
          "max": 142786560.0
        },
        "accuracy": {
          "n": 50,
          "mean": 0.9283333333333332,
          "median": 1.0,
          "std": 0.15199914965748537,
          "p10": 0.8475,
          "p25": 0.9041666666666667,
          "p75": 1.0,
          "p90": 1.0,
          "min": 0.08333333333333333,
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
          "mean": 0.009274819996207953,
          "median": 0.003491049981676042,
          "std": 0.012391157128552602,
          "p10": 0.002983369864523411,
          "p25": 0.003197775047738105,
          "p75": 0.004993750131689012,
          "p90": 0.03144032016862184,
          "min": 0.002631800016388297,
          "max": 0.048019699985161424
        },
        "wall_seconds": {
          "n": 50,
          "mean": 0.009274819996207953,
          "median": 0.003491049981676042,
          "std": 0.012391157128552602,
          "p10": 0.002983369864523411,
          "p25": 0.003197775047738105,
          "p75": 0.004993750131689012,
          "p90": 0.03144032016862184,
          "min": 0.002631800016388297,
          "max": 0.048019699985161424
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
          "mean": 0.005049931998364628,
          "median": 0.000575199956074357,
          "std": 0.00953639328226022,
          "p10": 0.00019075984600931407,
          "p25": 0.0004779250593855977,
          "p75": 0.0020851751905865967,
          "p90": 0.02176978990901262,
          "min": 8.119991980493069e-05,
          "max": 0.03735310002230108
        },
        "peak_cpu_bytes": {
          "n": 50,
          "mean": 2207195136.0,
          "median": 2207195136.0,
          "std": 0.0,
          "p10": 2207195136.0,
          "p25": 2207195136.0,
          "p75": 2207195136.0,
          "p90": 2207195136.0,
          "min": 2207195136.0,
          "max": 2207195136.0
        },
        "peak_gpu_bytes": {
          "n": 50,
          "mean": 17233541.12,
          "median": 17039360.0,
          "std": 418672.25472724304,
          "p10": 17039360.0,
          "p25": 17039360.0,
          "p75": 17039360.0,
          "p90": 18117120.0,
          "min": 17039360.0,
          "max": 18123264.0
        },
        "storage_bytes": {
          "n": 50,
          "mean": 12239.58,
          "median": 10451.0,
          "std": 6736.787577237115,
          "p10": 6355.0,
          "p25": 6465.75,
          "p75": 13432.75,
          "p90": 24632.2,
          "min": 6327.0,
          "max": 27760.0
        },
        "active_parameters": {
          "n": 50,
          "mean": 337.28,
          "median": 0.0,
          "std": 769.6131294225638,
          "p10": 0.0,
          "p25": 0.0,
          "p75": 0.0,
          "p90": 1801.0,
          "min": 0.0,
          "max": 2324.0
        },
        "total_parameters": {
          "n": 50,
          "mean": 337.28,
          "median": 0.0,
          "std": 769.6131294225638,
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
          "mean": 2028.6,
          "median": 6.0,
          "std": 4615.478664897331,
          "p10": 6.0,
          "p25": 6.0,
          "p75": 6.0,
          "p90": 10806.0,
          "min": 6.0,
          "max": 13944.0
        },
        "accuracy": {
          "n": 50,
          "mean": 0.9283333333333332,
          "median": 1.0,
          "std": 0.15199914965748537,
          "p10": 0.8475,
          "p25": 0.9041666666666667,
          "p75": 1.0,
          "p90": 1.0,
          "min": 0.08333333333333333,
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
          "mean": 1.1104963960079477,
          "median": 1.2420055500697345,
          "std": 0.35009790188571677,
          "p10": 0.6309911401243881,
          "p25": 0.6848382250755094,
          "p75": 1.2710819000494666,
          "p90": 1.433182709943503,
          "min": 0.5494733999948949,
          "max": 2.127380499849096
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
          "mean": 1.1104963960079477,
          "median": 1.2420055500697345,
          "std": 0.35009790188571677,
          "p10": 0.6309911401243881,
          "p25": 0.6848382250755094,
          "p75": 1.2710819000494666,
          "p90": 1.433182709943503,
          "min": 0.5494733999948949,
          "max": 2.127380499849096
        },
        "training_seconds": {
          "n": 50,
          "mean": 1.0189231799868868,
          "median": 1.13131169998087,
          "std": 0.3358422141330539,
          "p10": 0.5452261600876227,
          "p25": 0.6010694250580855,
          "p75": 1.1628922749659978,
          "p90": 1.322728719864972,
          "min": 0.5342180000152439,
          "max": 2.0260127999354154
        },
        "inference_seconds": {
          "n": 50,
          "mean": 0.021066837995313108,
          "median": 0.025397400022484362,
          "std": 0.01336967532156471,
          "p10": 0.0010380899999290706,
          "p25": 0.0023135750088840723,
          "p75": 0.02925020008115098,
          "p90": 0.03516819986980409,
          "min": 0.000521400012075901,
          "max": 0.04782909993082285
        },
        "peak_cpu_bytes": {
          "n": 50,
          "mean": 2207195136.0,
          "median": 2207195136.0,
          "std": 0.0,
          "p10": 2207195136.0,
          "p25": 2207195136.0,
          "p75": 2207195136.0,
          "p90": 2207195136.0,
          "min": 2207195136.0,
          "max": 2207195136.0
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
          "mean": 9261.24,
          "median": 11807.5,
          "std": 5353.039893788369,
          "p10": 829.0,
          "p25": 888.0
```

## Statistical summary

```json
{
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
  "gate_d": {
    "satisfied": true,
    "paired_scenarios": 50,
    "distinct_seeds": 5,
    "matched_information_budget": true,
    "adaptive_cumulative_acquisition_seconds": 13.500404400518164,
    "original_cumulative_acquisition_seconds": 56.82007719995454,
    "cost_reduction_fraction": 0.7624008085555898,
    "accuracy_diff_adaptive_minus_original": {
      "n": 50,
      "mean": 0.11433333333333334,
      "median": 0.0,
      "std": 0.3079701851164085,
      "p10": -0.10624999999999996,
      "p25": 0.0,
      "p75": 0.062499999999999944,
      "p90": 0.6708333333333335,
      "min": -0.375,
      "max": 0.9791666666666666
    },
    "accuracy_diff_bootstrap_ci95": {
      "n": 50,
      "mean": 0.11433333333333334,
      "ci95": [
        0.03525,
        0.2041666666666667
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
        "total_acquisition_seconds": 1.9877210010308772,
        "median_acquisition_seconds": 0.01887945004273206,
        "mean_accuracy": 0.46549999999999997,
        "median_accuracy": 0.334375,
        "paired_accuracy_diff_adaptive_minus_baseline": {
          "n": 50,
          "mean": 0.4628333333333333,
          "median": 0.56875,
          "std": 0.3480169897925105,
          "p10": 0.0,
          "p25": 0.0,
          "p75": 0.70234375,
          "p90": 0.9166666666666666,
          "min": 0.0,
          "max": 0.9791666666666666
        },
        "median_storage_bytes": 884.5,
        "median_peak_cpu_bytes": 2207195136.0,
        "warm_reuse_measured_rows": 50,
        "total_warm_reuse_seconds": 0.1765077004674822,
        "median_warm_reuse_seconds": 0.003378500114195049,
        "mean_warm_accuracy": 0.46549999999999997,
        "mean_warm_reuse_cost_included_in_cold_comparison": false
      },
      "symbolic_abstractions": {
        "n_paired": 50,
        "total_acquisition_seconds": 4.259095899062231,
        "median_acquisition_seconds": 0.051930999965406954,
        "mean_accuracy": 0.8653333333333333,
        "median_accuracy": 0.9895833333333333,
        "paired_accuracy_diff_adaptive_minus_baseline": {
          "n": 50,
          "mean": 0.063,
          "median": 0.0,
          "std": 0.20429355351814282,
          "p10": 0.0,
          "p25": 0.0,
          "p75": 0.0,
          "p90": 0.43875000000000003,
          "min": -0.7083333333333333,
          "max": 0.5833333333333333
        },
        "median_storage_bytes": 2495.0,
        "median_peak_cpu_bytes": 2207195136.0,
        "warm_reuse_measured_rows": 50,
        "total_warm_reuse_seconds": 0.1680540000088513,
        "median_warm_reuse_seconds": 0.0031122498912736773,
        "mean_warm_accuracy": 0.8653333333333333,
        "mean_warm_reuse_cost_included_in_cold_comparison": false
      },
      "symbolic_first_fallback": {
        "n_paired": 50,
        "total_acquisition_seconds": 10.653849899303168,
        "median_acquisition_seconds": 0.06249799998477101,
        "mean_accuracy": 0.9445833333333333,
        "median_accuracy": 1.0,
        "paired_accuracy_diff_adaptive_minus_baseline": {
          "n": 50,
          "mean": -0.016249999999999997,
          "median": 0.0,
          "std": 0.10095297759257651,
          "p10": 0.0,
          "p25": 0.0,
          "p75": 0.0,
          "p90": 0.0,
          "min": -0.7083333333333333,
          "max": 0.0
        },
        "median_storage_bytes": 2496.5,
        "median_peak_cpu_bytes": 2207195136.0,
        "warm_reuse_measured_rows": 50,
        "total_warm_reuse_seconds": 0.444461599458009,
        "median_warm_reuse_seconds": 0.003120100125670433,
        "mean_warm_accuracy": 0.9445833333333333,
        "mean_warm_reuse_cost_included_in_cold_comparison": false
      },
      "shared_monolithic_conditioned": {
        "n_paired": 50,
        "total_acquisition_seconds": 32.00745650054887,
        "median_acquisition_seconds": 0.6242052000015974,
        "mean_accuracy": 0.77625,
        "median_accuracy": 0.9541666666666666,
        "paired_accuracy_diff_adaptive_minus_baseline": {
          "n": 50,
          "mean": 0.15208333333333332,
          "median": 0.0,
          "std": 0.32373319522307625,
          "p10": -0.1275,
          "p25": 0.0,
          "p75": 0.27499999999999997,
          "p90": 0.7520833333333333,
          "min": -0.2916666666666667,
          "max": 0.9583333333333334
        },
        "median_storage_bytes": 12338.0,
        "median_peak_cpu_bytes": 2207195136.0,
        "warm_reuse_measured_rows": 50,
        "total_warm_reuse_seconds": 1.8037982005625963,
        "median_warm_reuse_seconds": 0.03476200008299202,
        "mean_warm_accuracy": 0.77625,
        "mean_warm_reuse_cost_included_in_cold_comparison": false
      },
      "monolithic_replay": {
        "n_paired": 50,
        "total_acquisition_seconds": 31.90156319970265,
        "median_acquisition_seconds": 0.6236932500032708,
        "mean_accuracy": 0.7796666666666667,
        "median_accuracy": 0.9479166666666667,
        "paired_accuracy_diff_adaptive_minus_baseline": {
          "n": 50,
          "mean": 0.14866666666666667,
          "median": 0.0,
          "std": 0.32118866708516597,
          "p10": -0.10041666666666664,
          "p25": 0.0,
          "p75": 0.2375,
          "p90": 0.7083333333333333,
          "min": -0.375,
          "max": 0.9375
        },
        "median_storage_bytes": 11582.0,
        "median_peak_cpu_bytes": 2207195136.0,
        "warm_reuse_measured_rows": 50,
        "total_warm_reuse_seconds": 1.8141363998875022,
        "median_warm_reuse_seconds": 0.03423164994455874,
        "mean_warm_accuracy": 0.7796666666666667,
        "mean_warm_reuse_cost_included_in_cold_comparison": false
      },
      "conventional_modular": {
        "n_paired": 50,
        "total_acquisition_seconds": 38.16744139813818,
        "median_acquisition_seconds": 0.745416949968785,
        "mean_accuracy": 0.8261041666666666,
        "median_accuracy": 0.8979166666666667,
        "paired_accuracy_diff_adaptive_minus_baseline": {
          "n": 50,
          "mean": 0.10222916666666666,
          "median": 0.04166666666666663,
          "std": 0.2059461456959379,
          "p10": -0.052499999999999936,
          "p25": 0.0,
          "p75": 0.26953125,
          "p90": 0.3770833333333334,
          "min": -0.4791666666666667,
          "max": 0.5833333333333334
        },
        "median_storage_bytes": 12751.0,
        "median_peak_cpu_bytes": 2207195136.0,
        "warm_reuse_measured_rows": 50,
        "total_warm_reuse_seconds": 2.1903862999752164,
        "median_warm_reuse_seconds": 0.04201125004328787,
        "mean_warm_accuracy": 0.8261041666666666,
        "mean_warm_reuse_cost_included_in_cold_comparison": false
      },
      "independent_neural_matched": {
        "n_paired": 50,
        "total_acquisition_seconds": 41.05707019963302,
        "median_acquisition_seconds": 0.7918351499829441,
        "mean_accuracy": 0.6960833333333334,
        "median_accuracy": 0.7916666666666667,
        "paired_accuracy_diff_adaptive_minus_baseline": {
          "n": 50,
          "mean": 0.23225,
          "median": 0.012500000000000011,
          "std": 0.3355768567914941,
          "p10": -0.07499999999999997,
          "p25": 0.0,
          "p75": 0.46875,
          "p90": 0.8125,
          "min": -0.2916666666666667,
          "max": 0.9583333333333334
        },
        "median_storage_bytes": 20531.0,
        "median_peak_cpu_bytes": 2207195136.0,
        "warm_reuse_measured_rows": 50,
        "total_warm_reuse_seconds": 5.102709200233221,
        "median_warm_reuse_seconds": 0.0967475000070408,
        "mean_warm_accuracy": 0.6960833333333334,
        "mean_warm_reuse_cost_included_in_cold_comparison": false
      },
      "conventional_hybrid": {
        "n_paired": 50,
        "total_acquisition_seconds": 55.52481980039738,
        "median_acquisition_seconds": 1.2420055500697345,
        "mean_accuracy": 0.8140000000000001,
        "median_accuracy": 0.9895833333333333,
        "paired_accuracy_diff_adaptive_minus_baseline": {
          "n": 50,
          "mean": 0.11433333333333334,
          "median": 0.0,
          "std": 0.3079701851164085,
          "p10": -0.10624999999999996,
          "p25": 0.0,
          "p75": 0.062499999999999944,
          "p90": 0.6708333333333335,
          "min": -0.375,
          "max": 0.9791666666666666
        },
        "median_storage_bytes": 11807.5,
        "median_peak_cpu_bytes": 2207195136.0,
        "warm_reuse_measured_rows": 50,
        "total_warm_reuse_seconds": 1.3956006984226406,
        "median_warm_reuse_seconds": 0.03421499999240041,
        "mean_warm_accuracy": 0.8140000000000001,
        "mean_warm_reuse_cost_included_in_cold_comparison": false
      },
      "original_m52_mesh": {
        "n_paired": 50,
        "total_acquisition_seconds": 56.82007719995454,
        "median_acquisition_seconds": 1.261954150046222,
        "mean_accuracy": 0.8140000000000001,
        "median_accuracy": 0.9895833333333333,
        "paired_accuracy_diff_adaptive_minus_baseline": {
          "n": 50,
          "mean": 0.11433333333333334,
          "median": 0.0,
          "std": 0.3079701851164085,
          "p10": -0.10624999999999996,
          "p25": 0.0,
          "p75": 0.062499999999999944,
          "p90": 0.6708333333333335,
          "min": -0.375,
          "max": 0.9791666666666666
        },
        "median_storage_bytes": 22173.5,
        "median_peak_cpu_bytes": 2207195136.0,
        "warm_reuse_measured_rows": 50,
        "total_warm_reuse_seconds": 1.4063191993627697,
        "median_warm_reuse_seconds": 0.034856250043958426,
        "mean_warm_accuracy": 0.8140000000000001,
        "mean_warm_reuse_cost_included_in_cold_comparison": false
      },
      "adaptive_m53_mesh": {
        "n_paired": 50,
        "total_acquisition_seconds": 13.500404400518164,
        "median_acquisition_seconds": 0.07735350006259978,
        "mean_accuracy": 0.9283333333333332,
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
        "median_storage_bytes": 10451.0,
        "median_peak_cpu_bytes": 2207195136.0,
        "warm_reuse_measured_rows": 50,
        "total_warm_reuse_seconds": 0.4637409998103976,
        "median_warm_reuse_seconds": 0.003491049981676042,
        "mean_warm_accuracy": 0.9283333333333332,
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
    "n": 79,
    "successes": 2,
    "rate": 0.02531645569620253,
    "wilson_95": [
      0.006970367306584818,
      0.08768584628891136
    ],
    "exact_binomial_95": [
      0.0030807807854193944,
      0.08847699279560312
    ],
    "failed_runs": 0,
    "missing_observations": 0,
    "censored_experiments": 0,
    "cluster_bootstrap": null,
    "threshold_sensitivity": {
      "all_success": false,
      "wilson_lower_bound": 0.006970367306584818
    }
  },
  "methods": {
    "binary": "Wilson 95% + exact binomial 95%",
    "paired": "pair
```

## Record integrity issues: 0
