# MeshConcept M5.2 independent validation report

## Decision: BLOCKED

Reasons:
- Gate A evaluator integrity/mutation coverage not satisfied
- Gate B verified permission isolation not established

## Independent gate results

| Gate | Satisfied | Status / key metrics |
|---|---|---|
| A | FAIL | requirements=28/28 rejected=True |
| B | FAIL | FAILED_OR_BLOCKED |
| C | FAIL | cat=1.0 num=0.87 reuse=0.9 |
| D | FAIL | HYPOTHESIS_REJECTED_OR_INCONCLUSIVE |
| E | FAIL | mesh_cold=None best_cold=None best=None mesh_acc=None best_acc=None |
| F | FAIL | n=0 acq=None ret=None mixed=None |
| G | FAIL | n=0 acc=None unseen=False |
| H | FAIL | NEGATIVE_OR_INCONCLUSIVE |
| I | FAIL | pred_acc=None plans=0 controls=False |
| J | FAIL | promoted=0 fpr=None quarantine=False |
| K | FAIL | INCOMPLETE_OR_QUALIFIED |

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
    "wall_seconds": 732.3247347997967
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
    "decision": "BLOCKED",
    "decision_reasons": [
      "Gate A evaluator integrity/mutation coverage not satisfied",
      "Gate B verified permission isolation not established"
    ],
    "gate_status": {
      "gate_a": false,
      "gate_b": false,
      "gate_c": false,
      "gate_d": false,
      "gate_e": false,
      "gate_f": false,
      "gate_g": false,
      "gate_h": false,
      "gate_i": false,
      "gate_j": false,
      "gate_k": false
    },
    "freeze_manifest_sha256": "eb15d866847445bc3e6f1487bfbbdd9459512ac53c39c4901536cf22101fe35a",
    "confirmation_manifest_sha256": "645d44b3b0a0042a918839d583e11f7e560d43b3ffcd59102c2f62c9b238c854",
    "seeds": [
      712492992,
      1105663743,
      720106320,
      921371275,
      959138099
    ]
  },
  "J": {
    "status": "COMPLETE",
    "decision": "BLOCKED",
    "all_gates_passed": false,
    "ledger_valid": true
  }
}
```

## Statistical summary

```json
{
  "gate_status": {
    "gate_a": false,
    "gate_b": false,
    "gate_c": false,
    "gate_d": false,
    "gate_e": false,
    "gate_f": false,
    "gate_g": false,
    "gate_h": false,
    "gate_i": false,
    "gate_j": false,
    "gate_k": false
  },
  "gate_d_details": {},
  "gate_h_details": {},
  "gate_j_false_promotion_interval": null,
  "gate_e_paired_aggregation_present": false,
  "method_note": "Wilson 95% and exact binomial 95% intervals for binary rates; paired bootstrap for paired accuracy/example differences; family/scenario/seed paired aggregation"
}
```

## Resource matrix summary

```json
{
  "by_architecture": {
    "hybrid_symbolic_neural": {
      "cold": {
        "acquisition_seconds": {
          "n": 35,
          "mean": 2.6602627257616924,
          "median": 3.1198529999237508,
          "std": 1.1567408294498498,
          "p10": 0.9633601801004261,
          "p25": 0.9977697000140324,
          "p75": 3.155730800353922,
          "p90": 4.253984280163422,
          "min": 0.9447520999237895,
          "max": 4.323818900156766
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
          "mean": 2.6602627257616924,
          "median": 3.1198529999237508,
          "std": 1.1567408294498498,
          "p10": 0.9633601801004261,
          "p25": 0.9977697000140324,
          "p75": 3.155730800353922,
          "p90": 4.253984280163422,
          "min": 0.9447520999237895,
          "max": 4.323818900156766
        },
        "training_seconds": {
          "n": 35,
          "mean": 1.8533485114441386,
          "median": 2.0264145000837743,
          "std": 0.7443239550046679,
          "p10": 0.878835700172931,
          "p25": 0.9032280498649925,
          "p75": 2.0552879001479596,
          "p90": 3.1638896200340243,
          "min": 0.8488652999512851,
          "max": 3.2169110998511314
        },
        "inference_seconds": {
          "n": 35,
          "mean": 0.03449527714401483,
          "median": 0.037659899797290564,
          "std": 0.010790477625095291,
          "p10": 0.010206740023568273,
          "p25": 0.03438530000858009,
          "p75": 0.04004530003294349,
          "p90": 0.04282941990531981,
          "min": 0.009804600151255727,
          "max": 0.05186830018647015
        },
        "peak_cpu_bytes": {
          "n": 35,
          "mean": 168759.34285714285,
          "median": 150017.0,
          "std": 85268.15064942543,
          "p10": 103974.6,
          "p25": 107162.0,
          "p75": 154087.5,
          "p90": 368220.8,
          "min": 99573.0,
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
          "mean": 0.05180741426801043,
          "median": 0.055872200056910515,
          "std": 0.01390170454264495,
          "p10": 0.020286280009895564,
          "p25": 0.054173349984921515,
          "p75": 0.058762299944646657,
          "p90": 0.06082251989282668,
          "min": 0.017895599827170372,
          "max": 0.06655089999549091
        },
        "wall_seconds": {
          "n": 35,
          "mean": 0.05180741426801043,
          "median": 0.055872200056910515,
          "std": 0.01390170454264495,
          "p10": 0.020286280009895564,
          "p25": 0.054173349984921515,
          "p75": 0.058762299944646657,
          "p90": 0.06082251989282668,
          "min": 0.017895599827170372,
          "max": 0.06655089999549091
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
          "mean": 0.0325843142877732,
          "median": 0.035388399846851826,
          "std": 0.0096818897645442,
          "p10": 0.010616120044142007,
          "p25": 0.033482749946415424,
          "p75": 0.037658600020222366,
          "p90": 0.03892866000533104,
          "min": 0.009300600038841367,
          "max": 0.04401569999754429
        },
        "peak_cpu_bytes": {
          "n": 35,
          "mean": 1096297.7428571428,
          "median": 1100388.0,
          "std": 10744.71562688008,
          "p10": 1070513.0,
          "p25": 1098874.0,
          "p75": 1101501.0,
          "p90": 1101788.0,
          "min": 1070454.0,
          "max": 1102183.0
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
          "mean": 2.924768359992387,
          "median": 2.9375934000127017,
          "std": 0.07023435982977298,
          "p10": 2.8255998600739987,
          "p25": 2.898535849992186,
          "p75": 2.9645386000629514,
          "p90": 2.9845857000444083,
          "min": 2.788306700065732,
          "max": 3.1455090001691133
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
          "mean": 2.924768359992387,
          "median": 2.9375934000127017,
          "std": 0.07023435982977298,
          "p10": 2.8255998600739987,
          "p25": 2.898535849992186,
          "p75": 2.9645386000629514,
          "p90": 2.9845857000444083,
          "min": 2.788306700065732,
          "max": 3.1455090001691133
        },
        "training_seconds": {
          "n": 35,
          "mean": 2.724122845767332,
          "median": 2.745107299881056,
          "std": 0.07210253827807328,
          "p10": 2.6133058002218603,
          "p25": 2.6923610500525683,
          "p75": 2.7699110000394285,
          "p90": 2.781750180060044,
          "min": 2.5762745996471494,
          "max": 2.8883409998379648
        },
        "inference_seconds": {
          "n": 35,
          "mean": 0.09726922001822719,
          "median": 0.09214369999244809,
          "std": 0.012994611428746925,
          "p10": 0.08651394005864858,
          "p25": 0.08867824997287244,
          "p75": 0.10694565006997436,
          "p90": 0.1113244601059705,
          "min": 0.08170070010237396,
          "max": 0.14389900001697242
        },
        "peak_cpu_bytes": {
          "n": 35,
          "mean": 147642.2857142857,
          "median": 148235.0,
          "std": 2835.7906830933994,
          "p10": 144077.6,
          "p25": 145066.0,
          "p75": 149456.0,
          "p90": 150954.2,
          "min": 142063.0,
          "max": 153409.0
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
          "median": 200
```

## Record integrity issues

Total: 21
- E[236]: artifact hash mismatch: artifacts/mesh_no_memory/B_periodic/seed_42_v1/neural/manifest.json
- E[258]: artifact hash mismatch: artifacts/mesh_no_memory/B_periodic/seed_43_v1/neural/manifest.json
- E[280]: artifact hash mismatch: artifacts/mesh_no_memory/B_periodic/seed_44_v1/neural/manifest.json
- E[302]: artifact hash mismatch: artifacts/mesh_no_memory/B_periodic/seed_45_v1/neural/manifest.json
- E[324]: artifact hash mismatch: artifacts/mesh_no_memory/B_periodic/seed_46_v1/neural/manifest.json
- E[346]: artifact hash mismatch: artifacts/mesh_no_memory/B_highdim/seed_42_v1/neural/manifest.json
- E[368]: artifact hash mismatch: artifacts/mesh_no_memory/B_highdim/seed_43_v1/neural/manifest.json
- E[390]: artifact hash mismatch: artifacts/mesh_no_memory/B_highdim/seed_44_v1/neural/manifest.json
- E[412]: artifact hash mismatch: artifacts/mesh_no_memory/B_highdim/seed_45_v1/neural/manifest.json
- E[434]: artifact hash mismatch: artifacts/mesh_no_memory/B_highdim/seed_46_v1/neural/manifest.json
- E[456]: artifact hash mismatch: artifacts/mesh_no_memory/C_periodic/seed_42_v1/neural/manifest.json
- E[478]: artifact hash mismatch: artifacts/mesh_no_memory/C_periodic/seed_43_v1/neural/manifest.json
- E[500]: artifact hash mismatch: artifacts/mesh_no_memory/C_periodic/seed_44_v1/neural/manifest.json
- E[522]: artifact hash mismatch: artifacts/mesh_no_memory/C_periodic/seed_45_v1/neural/manifest.json
- E[544]: artifact hash mismatch: artifacts/mesh_no_memory/C_periodic/seed_46_v1/neural/manifest.json
- E[566]: artifact hash mismatch: artifacts/mesh_no_memory/C_ternary_parity/seed_42_v1/neural/manifest.json
- E[588]: artifact hash mismatch: artifacts/mesh_no_memory/C_ternary_parity/seed_43_v1/neural/manifest.json
- E[610]: artifact hash mismatch: artifacts/mesh_no_memory/C_ternary_parity/seed_44_v1/neural/manifest.json
- E[632]: artifact hash mismatch: artifacts/mesh_no_memory/C_ternary_parity/seed_45_v1/neural/manifest.json
- E[654]: artifact hash mismatch: artifacts/mesh_no_memory/C_ternary_parity/seed_46_v1/neural/manifest.json
- E[676]: artifact hash mismatch: artifacts/mesh_no_memory/D_noisy_linear/seed_42_v1/neural/manifest.json

