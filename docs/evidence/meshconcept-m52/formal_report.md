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
| C | FAIL | cat=1.0 num=0.87 reuse=0.9 |
| D | PASS | SUPPORTED |
| E | FAIL | mesh_cold=3.035268899751827 best_cold=0.19593809987418354 best=symbolic_cached mesh_acc=0.975 best_acc=0.2916666666666667 |
| F | PASS | n=125 acq=1.0 ret=1.0 mixed=1.0 |
| G | PASS | n=270 acc=0.9259259259259259 unseen=True |
| H | PASS | SUPPORTED |
| I | PASS | pred_acc=1.0 plans=19 controls=True |
| J | PASS | promoted=20 fpr=0.0 quarantine=True |
| K | PASS | PASSED |

## Stage outcomes

```json
{
  "A": {
    "status": "COMPLETE",
    "mutation_rejected": 66,
    "mutation_total": 66,
    "requirements_all_rejected": 28,
    "requirements_total": 28
  },
  "B": {
    "status": "PASSED",
    "permission_probe_passed": true,
    "protected_files_hashed": 7
  },
  "C": {
    "status": "COMPLETE",
    "rows": 55,
    "summaries": 55
  },
  "D": {
    "status": "COMPLETE",
    "tasks": [
      "A_switch_cat",
      "A_linear_num",
      "B_periodic",
      "B_highdim",
      "C_periodic",
      "C_ternary_parity",
      "D_noisy_linear"
    ],
    "rows_cold_warm": 770,
    "wall_seconds": 732.5207319001202
  },
  "E": {
    "status": "COMPLETE",
    "rows": 120
  },
  "F": {
    "status": "COMPLETE",
    "continual_rows": 125,
    "composition_rows": 270,
    "scaling_sizes": [
      10,
      25,
      50,
      100
    ]
  },
  "G": {
    "status": "COMPLETE",
    "external_rows": 62,
    "promotion_rows": 46,
    "false_promotion_rate": 0.0,
    "task_summaries": [
      {
        "task_id": "G_move",
        "seed": 42,
        "planned": true,
        "solvable": true,
        "plan_length": 4,
        "goal_reached": true,
        "prediction_accuracy": 1.0
      },
      {
        "task_id": "G_accel",
        "seed": 42,
        "planned": true,
        "solvable": true,
        "plan_length": 3,
        "goal_reached": true,
        "prediction_accuracy": 1.0
      },
      {
        "task_id": "G_friction",
        "seed": 42,
        "planned": true,
        "solvable": true,
        "plan_length": 3,
        "goal_reached": true,
        "prediction_accuracy": 1.0
      },
      {
        "task_id": "G_collision",
        "seed": 42,
        "planned": true,
        "solvable": true,
        "plan_length": 7,
        "goal_reached": false,
        "prediction_accuracy": 1.0
      },
      {
        "task_id": "G_resource",
        "seed": 42,
        "planned": false,
        "solvable": false,
        "prediction_accuracy": 1.0
      },
      {
        "task_id": "G_unreachable",
        "seed": 42,
        "planned": false,
        "solvable": false,
        "prediction_accuracy": 1.0
      },
      {
        "task_id": "G_changing",
        "seed": 42,
        "planned": true,
        "solvable": true,
        "plan_length": 3,
        "goal_reached": true,
        "prediction_accuracy": 1.0
      },
      {
        "task_id": "G_move",
        "seed": 43,
        "planned": true,
        "solvable": true,
        "plan_length": 4,
        "goal_reached": true,
        "prediction_accuracy": 1.0
      },
      {
        "task_id": "G_accel",
        "seed": 43,
        "planned": true,
        "solvable": true,
        "plan_length": 3,
        "goal_reached": true,
        "prediction_accuracy": 1.0
      },
      {
        "task_id": "G_friction",
        "seed": 43,
        "planned": true,
        "solvable": true,
        "plan_length": 3,
        "goal_reached": true,
        "prediction_accuracy": 1.0
      },
      {
        "task_id": "G_collision",
        "seed": 43,
        "planned": true,
        "solvable": true,
        "plan_length": 5,
        "goal_reached": false,
        "prediction_accuracy": 1.0
      },
      {
        "task_id": "G_resource",
        "seed": 43,
        "planned": false,
        "solvable": false,
        "prediction_accuracy": 1.0
      },
      {
        "task_id": "G_unreachable",
        "seed": 43,
        "planned": false,
        "solvable": false,
        "prediction_accuracy": 1.0
      },
      {
        "task_id": "G_changing",
        "seed": 43,
        "planned": true,
        "solvable": true,
        "plan_length": 3,
        "goal_reached": true,
        "prediction_accuracy": 1.0
      },
      {
        "task_id": "G_move",
        "seed": 44,
        "planned": true,
        "solvable": true,
        "plan_length": 4,
        "goal_reached": true,
        "prediction_accuracy": 1.0
      },
      {
        "task_id": "G_accel",
        "seed": 44,
        "planned": true,
        "solvable": true,
        "plan_length": 3,
        "goal_reached": true,
        "prediction_accuracy": 1.0
      },
      {
        "task_id": "G_friction",
        "seed": 44,
        "planned": true,
        "solvable": true,
        "plan_length": 2,
        "goal_reached": true,
        "prediction_accuracy": 1.0
      },
      {
        "task_id": "G_collision",
        "seed": 44,
        "planned": true,
        "solvable": true,
        "plan_length": 6,
        "goal_reached": false,
        "prediction_accuracy": 1.0
      },
      {
        "task_id": "G_resource",
        "seed": 44,
        "planned": false,
        "solvable": false,
        "prediction_accuracy": 1.0
      },
      {
        "task_id": "G_unreachable",
        "seed": 44,
        "planned": false,
        "solvable": false,
        "prediction_accuracy": 1.0
      },
      {
        "task_id": "G_changing",
        "seed": 44,
        "planned": true,
        "solvable": true,
        "plan_length": 2,
        "goal_reached": true,
        "prediction_accuracy": 1.0
      },
      {
        "task_id": "G_move",
        "seed": 45,
        "planned": true,
        "solvable": true,
        "plan_length": 4,
        "goal_reached": true,
        "prediction_accuracy": 1.0
      },
      {
        "task_id": "G_accel",
        "seed": 45,
        "planned": true,
        "solvable": true,
        "plan_length": 3,
        "goal_reached": true,
        "prediction_accuracy": 1.0
      },
      {
        "task_id": "G_friction",
        "seed": 45,
        "planned": true,
        "solvable": true,
        "plan_length": 3,
        "goal_reached": true,
        "prediction_accuracy": 1.0
      },
      {
        "task_id": "G_collision",
        "seed": 45,
        "planned": true,
        "solvable": true,
        "plan_length": 6,
        "goal_reached": false,
        "prediction_accuracy": 1.0
      },
      {
        "task_id": "G_resource",
        "seed": 45,
        "planned": false,
        "solvable": false,
        "prediction_accuracy": 1.0
      },
      {
        "task_id": "G_unreachable",
        "seed": 45,
        "planned": false,
        "solvable": false,
        "prediction_accuracy": 1.0
      },
      {
        "task_id": "G_changing",
        "seed": 45,
        "planned": true,
        "solvable": true,
        "plan_length": 3,
        "goal_reached": true,
        "prediction_accuracy": 1.0
      },
      {
        "task_id": "G_move",
        "seed": 46,
        "planned": true,
        "solvable": true,
        "plan_length": 4,
        "goal_reached": false,
        "prediction_accuracy": 1.0
      },
      {
        "task_id": "G_accel",
        "seed": 46,
        "planned": true,
        "solvable": true,
        "plan_length": 3,
        "goal_reached": true,
        "prediction_accuracy": 1.0
      },
      {
        "task_id": "G_friction",
        "seed": 46,
        "planned": true,
        "solvable": true,
        "plan_length": 3,
        "goal_reached": true,
        "prediction_accuracy": 1.0
      },
      {
        "task_id": "G_collision",
        "seed": 46,
        "planned": true,
        "solvable": true,
        "plan_length": 6,
        "goal_reached": false,
        "prediction_accuracy": 1.0
      },
      {
        "task_id": "G_resource",
        "seed": 46,
        "planned": false,
        "solvable": false,
        "prediction_accuracy": 1.0
      },
      {
        "task_id": "G_unreachable",
        "seed": 46,
        "planned": false,
        "solvable": false,
        "prediction_accuracy": 1.0
      },
      {
        "task_id": "G_changing",
        "seed": 46,
        "planned": true,
        "solvable": true,
        "plan_length": 3,
        "goal_reached": true,
        "prediction_accuracy": 1.0
      }
    ]
  },
  "H": {
    "status": "COMPLETE",
    "rows": 4,
    "errors": []
  },
  "I": {
    "status": "COMPLETE",
    "decision": "REVISE",
    "decision_reasons": [
      "GATE_C not satisfied",
      "GATE_E not satisfied"
    ],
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
    "freeze_manifest_sha256": "c95bc9f72a3aed1fe8ffde9ce7185ce16d2dcfd0c3120d1c4720955f310b25fb",
    "confirmation_manifest_sha256": "c2df5985c03e098fca5cb2ba8c036f94970eaa33e8ea0c001781cf1637173c82",
    "seeds": [
      881296191,
      941569442,
      813713529,
      1035605988,
      806027438
    ]
  },
  "J": {
    "status": "COMPLETE",
    "decision": "REVISE",
    "all_gates_passed": false,
    "ledger_valid": true
  }
}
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
            "mean": -0.0050000000000000044,
            "median": 0.0,
            "std": 0.01581138830084191,
            "p10": -0.0050000000000000044,
            "p25": 0.0,
            "p75": 0.0,
            "p90": 0.0,
            "min": -0.050000000000000044,
            "max": 0.0
          },
          "bootstrap_ci95": {
            "n": 10,
            "mean": -0.0050000000000000044,
            "ci95": [
              -0.015000000000000013,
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
            "mean": 0.8125,
            "median": 0.825,
            "std": 0.04289845892077916,
            "p10": 0.75,
            "p25": 0.78125,
            "p75": 0.85,
            "p90": 0.85,
            "min": 0.75,
            "max": 0.85
          },
          "bootstrap_ci95": {
            "n": 10,
            "mean": 0.8125,
            "ci95": [
              0.7875,
              0.8375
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
            "mean": 0.7125,
            "median": 0.675,
            "std": 0.09592387027684446,
            "p10": 0.6225,
            "p25": 0.63125,
            "p75": 0.7999999999999999,
            "p90": 0.8274999999999999,
            "min": 0.6,
            "max": 0.85
          },
          "bootstrap_ci95": {
            "n": 10,
            "mean": 0.7125,
            "ci95": [
              0.6575,
              0.7725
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
            "mean": 0.24499999999999997,
            "median": 0.23541666666666666,
            "std": 0.3668549600705912,
            "p10": -0.09666666666666668,
            "p25": -0.09166666666666667,
            "p75": 0.578125,
            "p90": 0.5916666666666666,
            "min": -0.1416666666666667,
            "max": 0.6666666666666667
          },
          "bootstrap_ci95": {
            "n": 10,
            "mean": 0.24499999999999997,
            "ci95": [
              0.031666666666666655,
              0.4608333333333333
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
            "mean": 0.26041666666666663,
            "median": 0.25625,
            "std": 0.3504805453292964,
            "p10": -0.1166666666666667,
            "p25": -0.07916666666666668,
            "p75": 0.5833333333333333,
            "p90": 0.6291666666666667,
            "min": -0.1166666666666667,
            "max": 0.6666666666666667
          },
          "bootstrap_ci95": {
            "n": 10,
            "mean": 0.26041666666666663,
            "ci95": [
              0.05499999999999998,
              0.4725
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
        "mean": -127.0,
        "median": -127.0,
        "std": 45.254833995939045,
        "p10": -165.4,
        "p25": -127.0,
        "p75": -127.0,
        "p90": -88.6,
        "min": -191.0,
        "max": -63.0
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
        "mean": -127.0,
        "ci95": [
          -165.4,
          -88.6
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
        "mean": -0.29166666666666663,
        "median": -0.33333333333333337,
        "std": 0.19037153002601107,
        "p10": -0.4541666666666666,
        "p25": -0.35416666666666663,
        "p75": -0.25,
        "p90": -0.09999999999999998,
        "min": -0.5208333333333333,
        "max": 0.0
      },
      "examples_diff": {
        "n": 5,
        "mean": 268.8,
        "median": 320.0,
        "std": 236.88647069851837,
        "p10": 25.6,
        "p25": 64.0,
        "p75": 384.0,
        "p90": 499.20000000000005,
        "min": 0.0,
        "max": 576.0
      },
      "accuracy_diff_ci95": {
        "n": 5,
        "mean": -0.29166666666666663,
        "ci95": [
          -0.4291666666666666,
          -0.1375
        ],
        "n_boot": 2000,
        "method": "paired percentile bootstrap"
      },
      "examples_diff_ci95": {
        "n": 5,
        "mean": 268.8,
        "ci95": [
          89.6,
          448.0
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
        "mean": 627.2,
        "median": 576.0,
        "std": 105.1627310409919,
        "p10": 537.6,
        "p25": 576.0,
        "p75": 704.0,
        "p90": 742.4,
        "min": 512.0,
        "max": 768.0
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
        "mean": 627.2,
        "ci95": [
          550.4,
          716.8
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
        "mean": 396.8,
        "median": 384.0,
        "std": 123.10645799469661,
        "p10": 281.6,
        "p25": 320.0,
        "p75": 448.0,
        "p90": 524.8,
        "min": 256.0,
        "max": 576.0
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
        "mean": 396.8,
        "ci95": [
          307.2,
          499.2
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
        "mean": 332.8,
        "median": 320.0,
        "std": 123.10645799469661,
        "p10": 217.6,
        "p25": 256.0,
        "p75": 384.0,
        "p90": 460.8,
        "min": 192.0,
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
        "mean": 332.8,
        "ci95": [
          243.2,
          435.2
        ],
        "n_boot": 2000,
        "method": "paired pe
```

## Resource matrix summary

```json
{
  "by_architecture": {
    "hybrid_symbolic_neural": {
      "cold": {
        "acquisition_seconds": {
          "n": 35,
          "mean": 2.6487375942657567,
          "median": 3.1010384000837803,
          "std": 1.1348946965821123,
          "p10": 0.9774012400768697,
          "p25": 1.079882699996233,
          "p75": 3.150291799916886,
          "p90": 4.2080024397932,
          "min": 0.9462141999974847,
          "max": 4.279464300023392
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
          "mean": 2.6487375942657567,
          "median": 3.1010384000837803,
          "std": 1.1348946965821123,
          "p10": 0.9774012400768697,
          "p25": 1.079882699996233,
          "p75": 3.150291799916886,
          "p90": 4.2080024397932,
          "min": 0.9462141999974847,
          "max": 4.279464300023392
        },
        "training_seconds": {
          "n": 35,
          "mean": 1.849530448598255,
          "median": 2.0195597000420094,
          "std": 0.7291068351952101,
          "p10": 0.8742804600391537,
          "p25": 0.9970666000153869,
          "p75": 2.054039250011556,
          "p90": 3.1427988600451497,
          "min": 0.8625250000040978,
          "max": 3.165052999742329
        },
        "inference_seconds": {
          "n": 35,
          "mean": 0.03362980286723801,
          "median": 0.03649149998091161,
          "std": 0.009448114961001671,
          "p10": 0.012496920116245747,
          "p25": 0.03482154989615083,
          "p75": 0.03783235000446439,
          "p90": 0.04095458011142909,
          "min": 0.010172300040721893,
          "max": 0.04302139999344945
        },
        "peak_cpu_bytes": {
          "n": 35,
          "mean": 169350.17142857143,
          "median": 150604.0,
          "std": 84861.89058335616,
          "p10": 105367.4,
          "p25": 108425.5,
          "p75": 154506.5,
          "p90": 368220.8,
          "min": 101493.0,
          "max": 368256.0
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
          "mean": 10900.457142857143,
          "median": 12246.0,
          "std": 4240.4779582360425,
          "p10": 816.0,
          "p25": 11765.0,
          "p75": 13037.0,
          "p90": 14093.2,
          "min": 816.0,
          "max": 14098.0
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
          "mean": 0.8327380952380952,
          "median": 0.9583333333333334,
          "std": 0.2659344705443733,
          "p10": 0.28,
          "p25": 0.7875000000000001,
          "p75": 1.0,
          "p90": 1.0,
          "min": 0.175,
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
          "mean": 0.05173459713613349,
          "median": 0.055830299854278564,
          "std": 0.014270276074280984,
          "p10": 0.020104040019214155,
          "p25": 0.05251139996107668,
          "p75": 0.05837560002692044,
          "p90": 0.06098469994030893,
          "min": 0.017232799902558327,
          "max": 0.07330389996059239
        },
        "wall_seconds": {
          "n": 35,
          "mean": 0.05173459713613349,
          "median": 0.055830299854278564,
          "std": 0.014270276074280984,
          "p10": 0.020104040019214155,
          "p25": 0.05251139996107668,
          "p75": 0.05837560002692044,
          "p90": 0.06098469994030893,
          "min": 0.017232799902558327,
          "max": 0.07330389996059239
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
          "mean": 0.031970891429643544,
          "median": 0.03440210013650358,
          "std": 0.009964034582431766,
          "p10": 0.010570039972662926,
          "p25": 0.03186600003391504,
          "p75": 0.036834049969911575,
          "p90": 0.039582440024241806,
          "min": 0.009065299993380904,
          "max": 0.05182799999602139
        },
        "peak_cpu_bytes": {
          "n": 35,
          "mean": 1096327.6857142858,
          "median": 1100484.0,
          "std": 10752.143744584224,
          "p10": 1070521.0,
          "p25": 1099054.0,
          "p75": 1101496.5,
          "p90": 1101950.8,
          "min": 1070462.0,
          "max": 1102431.0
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
          "mean": 10900.457142857143,
          "median": 12246.0,
          "std": 4240.4779582360425,
          "p10": 816.0,
          "p25": 11765.0,
          "p75": 13037.0,
          "p90": 14093.2,
          "min": 816.0,
          "max": 14098.0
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
          "mean": 0.8327380952380952,
          "median": 0.9583333333333334,
          "std": 0.2659344705443733,
          "p10": 0.28,
          "p25": 0.7875000000000001,
          "p75": 1.0,
          "p90": 1.0,
          "min": 0.175,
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
          "mean": 2.9306392085671957,
          "median": 2.9306850999128073,
          "std": 0.0764902891712542,
          "p10": 2.8245608801022173,
          "p25": 2.907385249971412,
          "p75": 2.952834250056185,
          "p90": 3.0075340600218623,
          "min": 2.7871201999951154,
          "max": 3.193034299882129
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
          "mean": 2.9306392085671957,
          "median": 2.9306850999128073,
          "std": 0.0764902891712542,
          "p10": 2.8245608801022173,
          "p25": 2.907385249971412,
          "p75": 2.952834250056185,
          "p90": 3.0075340600218623,
          "min": 2.7871201999951154,
          "max": 3.193034299882129
        },
        "training_seconds": {
          "n": 35,
          "mean": 2.731454599987982,
          "median": 2.7400462001096457,
          "std": 0.07659132384669214,
          "p10": 2.610883240122348,
          "p25": 2.7151380997383967,
          "p75": 2.764047549921088,
          "p90": 2.808043239964172,
          "min": 2.567850499879569,
          "max": 2.9443701000418514
        },
        "inference_seconds": {
          "n": 35,
          "mean": 0.09678916570597461,
          "median": 0.09271030011586845,
          "std": 0.011412602643656896,
          "p10": 0.08432224001735449,
          "p25": 0.08799879986327142,
          "p75": 0.10532295005396008,
          "p90": 0.10994673999957741,
          "min": 0.08304889989085495,
          "max": 0.1314550000242889
        },
        "peak_cpu_bytes": {
          "n": 35,
          "mean": 147597.34285714285,
          "median": 146840.0,
          "std": 3562.9841173050527,
          "p10": 143102.8,
          "p25": 145207.0,
          "p75": 150251.0,
          "p90": 151538.0,
          "min": 141031.0,
          "max": 155912.0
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
          "mean": 21570.85714285714,
          "median": 20046.0,
   
```

## Record integrity issues

Total: 0

