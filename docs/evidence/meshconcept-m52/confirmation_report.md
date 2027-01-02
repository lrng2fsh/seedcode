# MeshConcept M5.2 independent validation report

## Decision: REVISE

Reasons:
- GATE_C not satisfied
- GATE_E not satisfied

## Independent gate results

| Gate | Satisfied | Status / key metrics |
|---|---|---|
| A | PASS | requirements=28/28 rejected=True |
| B | PASS | PASSED |
| C | FAIL | cat=1.0 num=0.838 reuse=0.8871428571428571 |
| D | PASS | SUPPORTED |
| E | FAIL | mesh_cold=3.0707730997819453 best_cold=0.1991759999655187 best=symbolic_cached mesh_acc=1.0 best_acc=0.2916666666666667 |
| F | PASS | n=125 acq=1.0 ret=1.0 mixed=1.0 |
| G | PASS | n=270 acc=0.9259259259259259 unseen=True |
| H | PASS | SUPPORTED |
| I | PASS | pred_acc=0.9928571428571429 plans=21 controls=True |
| J | PASS | promoted=19 fpr=0.0 quarantine=True |
| K | PASS | PASSED |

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
    "gate_g": true,
    "gate_h": true,
    "gate_i": true,
    "gate_j": true,
    "gate_k": true
  },
  "gate_d_details": {
    "A": {
      "arms": [
        "hybrid_symbolic_neural",
        "independent_neural",
        "mesh_full",
        "symbolic_cached"
      ],
      "comparisons": {
        "independent_neural": {
          "accuracy_diff": {
            "n": 10,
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
          "bootstrap_ci95": {
            "n": 10,
            "mean": 0.0,
            "ci95": [
              0.0,
              0.0
            ],
            "n_boot": 2000,
            "method": "paired percentile bootstrap"
          },
          "seed_pairs": 10,
          "winning": false
        },
        "hybrid_symbolic_neural": {
          "accuracy_diff": {
            "n": 10,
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
          "bootstrap_ci95": {
            "n": 10,
            "mean": 0.0,
            "ci95": [
              0.0,
              0.0
            ],
            "n_boot": 2000,
            "method": "paired percentile bootstrap"
          },
          "seed_pairs": 10,
          "winning": false
        }
      },
      "winning_neural_arms": []
    },
    "B": {
      "arms": [
        "hybrid_symbolic_neural",
        "independent_neural",
        "mesh_full",
        "symbolic_cached"
      ],
      "comparisons": {
        "independent_neural": {
          "accuracy_diff": {
            "n": 10,
            "mean": 0.825,
            "median": 0.8374999999999999,
            "std": 0.028867513459481294,
            "p10": 0.7975,
            "p25": 0.7999999999999999,
            "p75": 0.85,
            "p90": 0.85,
            "min": 0.775,
            "max": 0.85
          },
          "bootstrap_ci95": {
            "n": 10,
            "mean": 0.825,
            "ci95": [
              0.8074999999999999,
              0.8424999999999999
            ],
            "n_boot": 2000,
            "method": "paired percentile bootstrap"
          },
          "seed_pairs": 10,
          "winning": true
        },
        "hybrid_symbolic_neural": {
          "accuracy_diff": {
            "n": 10,
            "mean": 0.7224999999999999,
            "median": 0.7875,
            "std": 0.127720397744448,
            "p10": 0.59,
            "p25": 0.60625,
            "p75": 0.81875,
            "p90": 0.85,
            "min": 0.5,
            "max": 0.85
          },
          "bootstrap_ci95": {
            "n": 10,
            "mean": 0.7224999999999999,
            "ci95": [
              0.6425,
              0.7975
            ],
            "n_boot": 2000,
            "method": "paired percentile bootstrap"
          },
          "seed_pairs": 10,
          "winning": true
        }
      },
      "winning_neural_arms": [
        "independent_neural",
        "hybrid_symbolic_neural"
      ]
    },
    "C": {
      "arms": [
        "hybrid_symbolic_neural",
        "independent_neural",
        "mesh_full",
        "symbolic_cached"
      ],
      "comparisons": {
        "independent_neural": {
          "accuracy_diff": {
            "n": 10,
            "mean": 0.22916666666666666,
            "median": 0.23541666666666666,
            "std": 0.3650004227969816,
            "p10": -0.1416666666666667,
            "p25": -0.11041666666666669,
            "p75": 0.578125,
            "p90": 0.5833333333333333,
            "min": -0.1416666666666667,
            "max": 0.5833333333333333
          },
          "bootstrap_ci95": {
            "n": 10,
            "mean": 0.22916666666666666,
            "ci95": [
              0.01874999999999998,
              0.4395833333333333
            ],
            "n_boot": 2000,
            "method": "paired percentile bootstrap"
          },
          "seed_pairs": 10,
          "winning": true
        },
        "hybrid_symbolic_neural": {
          "accuracy_diff": {
            "n": 10,
            "mean": 0.26999999999999996,
            "median": 0.27291666666666664,
            "std": 0.3402511327436447,
            "p10": -0.06916666666666668,
            "p25": -0.041666666666666685,
            "p75": 0.5833333333333333,
            "p90": 0.5895833333333332,
            "min": -0.09166666666666667,
            "max": 0.6458333333333333
          },
          "bootstrap_ci95": {
            "n": 10,
            "mean": 0.26999999999999996,
            "ci95": [
              0.07499999999999998,
              0.4691666666666666
            ],
            "n_boot": 2000,
            "method": "paired percentile bootstrap"
          },
          "seed_pairs": 10,
          "winning": true
        }
      },
      "winning_neural_arms": [
        "independent_neural",
        "hybrid_symbolic_neural"
      ]
    },
    "D": {
      "arms": [
        "hybrid_symbolic_neural",
        "independent_neural",
        "mesh_full",
        "symbolic_cached"
      ],
      "comparisons": {
        "independent_neural": {
          "accuracy_diff": {
            "n": 5,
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
          "bootstrap_ci95": {
            "n": 5,
            "mean": 0.0,
            "ci95": [
              0.0,
              0.0
            ],
            "n_boot": 2000,
            "method": "paired percentile bootstrap"
          },
          "seed_pairs": 5,
          "winning": false
        },
        "hybrid_symbolic_neural": {
          "accuracy_diff": {
            "n": 5,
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
          "bootstrap_ci95": {
            "n": 5,
            "mean": 0.0,
            "ci95": [
              0.0,
              0.0
            ],
            "n_boot": 2000,
            "method": "paired percentile bootstrap"
          },
          "seed_pairs": 5,
          "winning": false
        }
      },
      "winning_neural_arms": []
    }
  },
  "gate_h_details": {
    "transfer_categorical:compositional_reuse": {
      "accuracy_diff": {
        "n": 5,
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
      "examples_diff": {
        "n": 5,
        "mean": -82.2,
        "median": -63.0,
        "std": 62.379483806777365,
        "p10": -139.8,
        "p25": -63.0,
        "p75": -63.0,
        "p90": -43.8,
        "min": -191.0,
        "max": -31.0
      },
      "accuracy_diff_ci95": {
        "n": 5,
        "mean": 0.0,
        "ci95": [
          0.0,
          0.0
        ],
        "n_boot": 2000,
        "method": "paired percentile bootstrap"
      },
      "examples_diff_ci95": {
        "n": 5,
        "mean": -82.2,
        "ci95": [
          -139.8,
          -43.8
        ],
        "n_boot": 2000,
        "method": "paired percentile bootstrap"
      },
      "benefit": true,
      "n_pairs": 5
    },
    "transfer_categorical:distillation_replay": {
      "accuracy_diff": {
        "n": 5,
        "mean": -0.3583333333333333,
        "median": -0.29166666666666663,
        "std": 0.19398507244974633,
        "p10": -0.5666666666666667,
        "p25": -0.5416666666666667,
        "p75": -0.22916666666666663,
        "p90": -0.17916666666666667,
        "min": -0.5833333333333333,
        "max": -0.14583333333333337
      },
      "examples_diff": {
        "n": 5,
        "mean": 569.6,
        "median": 512.0,
        "std": 150.77400306418878,
        "p10": 473.6,
        "p25": 512.0,
        "p75": 544.0,
        "p90": 716.8,
        "min": 448.0,
        "max": 832.0
      },
      "accuracy_diff_ci95": {
        "n": 5,
        "mean": -0.3583333333333333,
        "ci95": [
          -0.5083333333333333,
          -0.20833333333333331
        ],
        "n_boot": 2000,
        "method": "paired percentile bootstrap"
      },
      "examples_diff_ci95": {
        "n": 5,
        "mean": 569.6,
        "ci95": [
          480.0,
          704.0
        ],
        "n_boot": 2000,
        "method": "paired percentile bootstrap"
      },
      "benefit": false,
      "n_pairs": 5
    },
    "transfer_categorical:frozen_feature": {
      "accuracy_diff": {
        "n": 5,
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
      "examples_diff": {
        "n": 5,
        "mean": 672.0,
        "median": 640.0,
        "std": 84.6640419540669,
        "p10": 601.6,
        "p25": 640.0,
        "p75": 704.0,
        "p90": 761.6,
        "min": 576.0,
        "max": 800.0
      },
      "accuracy_diff_ci95": {
        "n": 5,
        "mean": 0.0,
        "ci95": [
          0.0,
          0.0
        ],
        "n_boot": 2000,
        "method": "paired percentile bootstrap"
      },
      "examples_diff_ci95": {
        "n": 5,
        "mean": 672.0,
        "ci95": [
          614.4,
          742.4
        ],
        "n_boot": 2000,
        "method": "paired percentile bootstrap"
      },
      "benefit": false,
      "n_pairs": 5
    },
    "transfer_categorical:partial_layer": {
      "accuracy_diff": {
        "n": 5,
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
      "examples_diff": {
        "n": 5,
        "mean": 403.2,
        "median": 384.0,
        "std": 77.0662053042707,
        "p10": 332.8,
        "p25": 352.0,
        "p75": 448.0,
        "p90": 486.4,
        "min": 320.0,
        "max": 512.0
      },
      "accuracy_diff_ci95": {
        "n": 5,
        "mean": 0.0,
        "ci95": [
          0.0,
          0.0
        ],
        "n_boot": 2000,
        "method": "paired percentile bootstrap"
      },
      "examples_diff_ci95": {
        "n": 5,
        "mean": 403.2,
        "ci95": [
          345.6,
          460.8
        ],
        "n_boot": 2000,
        "method": "paired percentile bootstrap"
      },
      "benefit": false,
      "n_pairs": 5
    },
    "transfer_categorical:related_init": {
      "accuracy_diff": {
        "n": 5,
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
      "examples_diff": {
        "n": 5,
        "mean": 288.0,
        "median": 320.0,
        "std": 96.0,
        "p10": 192.0,
        "p25": 288.0,
        "p75": 320.0,
        "p90": 358.4,
        "min": 128.0,
        "max": 384.0
      },
      "accuracy_diff_ci95": {
        "n": 5,
        "mean": 0.0,
        "ci95": [
          0.0,
          0.0
        ],
        "n_boot": 2000,
        "method": "paired percentile bootstrap"
      },
      "examples_diff_ci95": {
        "n": 5,
        "mean": 288.0,
        "ci95": [
          204.8,
          352.0
        ],
        "n_boot": 2000,
        "method": "paired percentile bootstrap"
      
```

## Resource matrix summary

```json
{
  "by_architecture": {
    "hybrid_symbolic_neural": {
      "cold": {
        "acquisition_seconds": {
          "n": 35,
          "mean": 2.6652417600487492,
          "median": 3.1213872998487204,
          "std": 1.1449768002205503,
          "p10": 0.9871413998771459,
          "p25": 1.0209022499620914,
          "p75": 3.163429750013165,
          "p90": 4.2227483202703295,
          "min": 0.962062899954617,
          "max": 4.292064599925652
        },
        "reuse_seconds": {
          "n": 35,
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
          "n": 35,
          "mean": 2.6652417600487492,
          "median": 3.1213872998487204,
          "std": 1.1449768002205503,
          "p10": 0.9871413998771459,
          "p25": 1.0209022499620914,
          "p75": 3.163429750013165,
          "p90": 4.2227483202703295,
          "min": 0.962062899954617,
          "max": 4.292064599925652
        },
        "training_seconds": {
          "n": 35,
          "mean": 1.863628460014505,
          "median": 2.0343041999731213,
          "std": 0.7369952256451402,
          "p10": 0.8852812598925084,
          "p25": 0.929098199820146,
          "p75": 2.07060890016146,
          "p90": 3.1505988602526487,
          "min": 0.8755089000333101,
          "max": 3.1992327999323606
        },
        "inference_seconds": {
          "n": 35,
          "mean": 0.033312311442568895,
          "median": 0.03648300003260374,
          "std": 0.009961408011586593,
          "p10": 0.010311640053987502,
          "p25": 0.0343506500357762,
          "p75": 0.03851480002049357,
          "p90": 0.040373799949884416,
          "min": 0.008986900094896555,
          "max": 0.041546399937942624
        },
        "peak_cpu_bytes": {
          "n": 35,
          "mean": 169770.88571428572,
          "median": 152016.0,
          "std": 85987.41014233744,
          "p10": 105158.0,
          "p25": 106869.0,
          "p75": 155642.0,
          "p90": 368276.0,
          "min": 101176.0,
          "max": 381644.0
        },
        "peak_gpu_bytes": {
          "n": 35,
          "mean": 18171392.0,
          "median": 18170368.0,
          "std": 2589.9425385404165,
          "p10": 18168320.0,
          "p25": 18169856.0,
          "p75": 18174464.0,
          "p90": 18176000.0,
          "min": 18168320.0,
          "max": 18176000.0
        },
        "storage_bytes": {
          "n": 35,
          "mean": 10911.028571428571,
          "median": 12258.0,
          "std": 4244.736446372102,
          "p10": 816.0,
          "p25": 11777.0,
          "p75": 13049.0,
          "p90": 14100.2,
          "min": 816.0,
          "max": 14112.0
        },
        "active_parameters": {
          "n": 35,
          "mean": 1629.857142857143,
          "median": 1801.0,
          "std": 699.5903062783643,
          "p10": 0.0,
          "p25": 1761.0,
          "p75": 1921.0,
          "p90": 2324.0,
          "min": 0.0,
          "max": 2324.0
        },
        "total_parameters": {
          "n": 35,
          "mean": 1629.857142857143,
          "median": 1801.0,
          "std": 699.5903062783643,
          "p10": 0.0,
          "p25": 1761.0,
          "p75": 1921.0,
          "p90": 2324.0,
          "min": 0.0,
          "max": 2324.0
        },
        "external_queries": {
          "n": 35,
          "mean": 173.71428571428572,
          "median": 160.0,
          "std": 22.00076392867707,
          "p10": 160.0,
          "p25": 160.0,
          "p75": 208.0,
          "p90": 208.0,
          "min": 160.0,
          "max": 208.0
        },
        "optimizer_updates": {
          "n": 35,
          "mean": 480.0,
          "median": 560.0,
          "std": 128.3377895839496,
          "p10": 280.0,
          "p25": 280.0,
          "p75": 560.0,
          "p90": 560.0,
          "min": 280.0,
          "max": 560.0
        },
        "estimated_flops": {
          "n": 35,
          "mean": 157401600.0,
          "median": 193643520.0,
          "std": 69861251.27932803,
          "p10": 53760.0,
          "p25": 124938240.0,
          "p75": 193643520.0,
          "p90": 206545920.0,
          "min": 53760.0,
          "max": 206545920.0
        },
        "accuracy": {
          "n": 35,
          "mean": 0.8383333333333333,
          "median": 0.975,
          "std": 0.26334442456166113,
          "p10": 0.26,
          "p25": 0.8145833333333333,
          "p75": 1.0,
          "p90": 1.0,
          "min": 0.2,
          "max": 1.0
        },
        "n": 35
      },
      "warm": {
        "acquisition_seconds": {
          "n": 35,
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
          "n": 35,
          "mean": 0.05253332857973873,
          "median": 0.05528409988619387,
          "std": 0.015530776508359512,
          "p10": 0.018953260080888868,
          "p25": 0.054498399957083166,
          "p75": 0.059090199996717274,
          "p90": 0.06174183995462954,
          "min": 0.01745619997382164,
          "max": 0.08978009992279112
        },
        "wall_seconds": {
          "n": 35,
          "mean": 0.05253332857973873,
          "median": 0.05528409988619387,
          "std": 0.015530776508359512,
          "p10": 0.018953260080888868,
          "p25": 0.054498399957083166,
          "p75": 0.059090199996717274,
          "p90": 0.06174183995462954,
          "min": 0.01745619997382164,
          "max": 0.08978009992279112
        },
        "training_seconds": {
          "n": 35,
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
          "n": 35,
          "mean": 0.03303498571871647,
          "median": 0.03470410010777414,
          "std": 0.010930641220576406,
          "p10": 0.010297180013731122,
          "p25": 0.033587749931029975,
          "p75": 0.03772234998177737,
          "p90": 0.03974640006199479,
          "min": 0.009147800039499998,
          "max": 0.06173710012808442
        },
        "peak_cpu_bytes": {
          "n": 35,
          "mean": 1096965.9714285715,
          "median": 1101632.0,
          "std": 10912.486190236432,
          "p10": 1070780.2,
          "p25": 1099511.5,
          "p75": 1102197.0,
          "p90": 1102586.0,
          "min": 1070777.0,
          "max": 1102778.0
        },
        "peak_gpu_bytes": {
          "n": 35,
          "mean": 17954377.14285714,
          "median": 18107904.0,
          "std": 379016.7693183744,
          "p10": 17039360.0,
          "p25": 18100736.0,
          "p75": 18107904.0,
          "p90": 18108928.0,
          "min": 17039360.0,
          "max": 18108928.0
        },
        "storage_bytes": {
          "n": 35,
          "mean": 10911.028571428571,
          "median": 12258.0,
          "std": 4244.736446372102,
          "p10": 816.0,
          "p25": 11777.0,
          "p75": 13049.0,
          "p90": 14100.2,
          "min": 816.0,
          "max": 14112.0
        },
        "active_parameters": {
          "n": 35,
          "mean": 1629.857142857143,
          "median": 1801.0,
          "std": 699.5903062783643,
          "p10": 0.0,
          "p25": 1761.0,
          "p75": 1921.0,
          "p90": 2324.0,
          "min": 0.0,
          "max": 2324.0
        },
        "total_parameters": {
          "n": 35,
          "mean": 1629.857142857143,
          "median": 1801.0,
          "std": 699.5903062783643,
          "p10": 0.0,
          "p25": 1761.0,
          "p75": 1921.0,
          "p90": 2324.0,
          "min": 0.0,
          "max": 2324.0
        },
        "external_queries": {
          "n": 35,
          "mean": 173.71428571428572,
          "median": 160.0,
          "std": 22.00076392867707,
          "p10": 160.0,
          "p25": 160.0,
          "p75": 208.0,
          "p90": 208.0,
          "min": 160.0,
          "max": 208.0
        },
        "optimizer_updates": {
          "n": 35,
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
          "n": 35,
          "mean": 9780.0,
          "median": 10806.0,
          "std": 4195.486229971724,
          "p10": 6.0,
          "p25": 10566.0,
          "p75": 11526.0,
          "p90": 13944.0,
          "min": 6.0,
          "max": 13944.0
        },
        "accuracy": {
          "n": 35,
          "mean": 0.8383333333333333,
          "median": 0.975,
          "std": 0.26334442456166113,
          "p10": 0.26,
          "p25": 0.8145833333333333,
          "p75": 1.0,
          "p90": 1.0,
          "min": 0.2,
          "max": 1.0
        },
        "n": 35
      },
      "unknown_rows": 0
    },
    "independent_neural": {
      "cold": {
        "acquisition_seconds": {
          "n": 35,
          "mean": 2.9610812085547615,
          "median": 2.9626110000535846,
          "std": 0.08252601684762874,
          "p10": 2.8361977401189504,
          "p25": 2.9333025999367237,
          "p75": 2.989191500004381,
          "p90": 3.049281279882416,
          "min": 2.806606899946928,
          "max": 3.1677763999905437
        },
        "reuse_seconds": {
          "n": 35,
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
          "n": 35,
          "mean": 2.9610812085547615,
          "median": 2.9626110000535846,
          "std": 0.08252601684762874,
          "p10": 2.8361977401189504,
          "p25": 2.9333025999367237,
          "p75": 2.989191500004381,
          "p90": 3.049281279882416,
          "min": 2.806606899946928,
          "max": 3.1677763999905437
        },
        "training_seconds": {
          "n": 35,
          "mean": 2.7563763542965587,
          "median": 2.7647307999432087,
          "std": 0.09057290138020513,
          "p10": 2.626799499802291,
          "p25": 2.7136030001565814,
          "p75": 2.7869942500256,
          "p90": 2.8464902002364396,
          "min": 2.5633118997793645,
          "max": 2.9649060999508947
        },
        "inference_seconds": {
          "n": 35,
          "mean": 0.10084284860640765,
          "median": 0.09298479999415576,
          "std": 0.01620599233757394,
          "p10": 0.08708975994959474,
          "p25": 0.09060065005905926,
          "p75": 0.10792150010820478,
          "p90": 0.12496384009718897,
          "min": 0.08447590004652739,
          "max": 0.15196359995752573
        },
        "peak_cpu_bytes": {
          "n": 35,
          "mean": 148723.62857142856,
          "median": 148285.0,
          "std": 4160.007862589532,
          "p10": 145452.4,
          "p25": 146783.0,
          "p75": 150046.0,
          "p90": 152155.2,
          "min": 141343.0,
          "max": 166927.0
        },
        "peak_gpu_bytes": {
          "n": 35,
          "mean": 18151716.57142857,
          "median": 18146816.0,
          "std": 7734.306593832117,
          "p10": 18146304.0,
          "p25": 18146816.0,
          "p75": 18159104.0,
          "p90": 18167296.0,
          "min": 18146304.0,
          "max": 18167296.0
        },
        "storage_bytes": {
          "n": 35,
          "mean": 21614.057142857142,
          "median": 20091.0,
          "std": 2184.158
```

## Record integrity issues

Total: 0

