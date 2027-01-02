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
| C | FAIL | cat=1.0 num=0.858 reuse=0.8942857142857144 |
| D | FAIL | HYPOTHESIS_REJECTED_OR_INCONCLUSIVE |
| E | FAIL | mesh_cold=None best_cold=None best=None mesh_acc=None best_acc=None |
| F | FAIL | n=0 acq=None ret=None mixed=None |
| G | FAIL | n=0 acc=None unseen=False |
| H | FAIL | NEGATIVE_OR_INCONCLUSIVE |
| I | FAIL | pred_acc=None plans=0 controls=False |
| J | FAIL | promoted=0 fpr=None quarantine=False |
| K | FAIL | INCOMPLETE_OR_QUALIFIED |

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
          "mean": 2.6852242485952695,
          "median": 3.1331445001997054,
          "std": 1.1641642920438053,
          "p10": 0.9708621199708432,
          "p25": 1.0632541999220848,
          "p75": 3.1987350499257445,
          "p90": 4.254527520295232,
          "min": 0.9524226998910308,
          "max": 4.61503649991937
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
          "mean": 2.6852242485952695,
          "median": 3.1331445001997054,
          "std": 1.1641642920438053,
          "p10": 0.9708621199708432,
          "p25": 1.0632541999220848,
          "p75": 3.1987350499257445,
          "p90": 4.254527520295232,
          "min": 0.9524226998910308,
          "max": 4.61503649991937
        },
        "training_seconds": {
          "n": 35,
          "mean": 1.8772452285779373,
          "median": 2.046113600023091,
          "std": 0.7513267900443275,
          "p10": 0.8960468600038439,
          "p25": 0.9722392500843853,
          "p75": 2.084894949919544,
          "p90": 3.1726073602214457,
          "min": 0.852346200030297,
          "max": 3.4179043998010457
        },
        "inference_seconds": {
          "n": 35,
          "mean": 0.03407877718231508,
          "median": 0.03680460015311837,
          "std": 0.010470066897951111,
          "p10": 0.010905279917642475,
          "p25": 0.03377565008122474,
          "p75": 0.03949714999180287,
          "p90": 0.04129648008383811,
          "min": 0.00955029996111989,
          "max": 0.047420799965038896
        },
        "peak_cpu_bytes": {
          "n": 35,
          "mean": 169955.0,
          "median": 152035.0,
          "std": 85958.31503049808,
          "p10": 105041.4,
          "p25": 107140.5,
          "p75": 155294.5,
          "p90": 368276.0,
          "min": 101063.0,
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
          "mean": 10910.971428571429,
          "median": 12257.0,
          "std": 4244.7185903101245,
          "p10": 816.0,
          "p25": 11778.0,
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
          "mean": 0.8355952380952381,
          "median": 0.975,
          "std": 0.26829759926999525,
          "p10": 0.25,
          "p25": 0.825,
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
          "mean": 0.0529801114395793,
          "median": 0.05722049996256828,
          "std": 0.014733992753868764,
          "p10": 0.019057159870862962,
          "p25": 0.05431085010059178,
          "p75": 0.060894599999301136,
          "p90": 0.06251637991517782,
          "min": 0.017660400131717324,
          "max": 0.06796979997307062
        },
        "wall_seconds": {
          "n": 35,
          "mean": 0.0529801114395793,
          "median": 0.05722049996256828,
          "std": 0.014733992753868764,
          "p10": 0.019057159870862962,
          "p25": 0.05431085010059178,
          "p75": 0.060894599999301136,
          "p90": 0.06251637991517782,
          "min": 0.017660400131717324,
          "max": 0.06796979997307062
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
          "mean": 0.03299655712741826,
          "median": 0.03592299995943904,
          "std": 0.010023916986196986,
          "p10": 0.010405579907819628,
          "p25": 0.03273640002589673,
          "p75": 0.038540199981071055,
          "p90": 0.04086397993378341,
          "min": 0.00927029992453754,
          "max": 0.04520580009557307
        },
        "peak_cpu_bytes": {
          "n": 35,
          "mean": 1096958.5428571429,
          "median": 1101248.0,
          "std": 10916.160748667835,
          "p10": 1070772.2,
          "p25": 1099280.5,
          "p75": 1102270.5,
          "p90": 1102639.4,
          "min": 1070769.0,
          "max": 1103088.0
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
          "mean": 10910.971428571429,
          "median": 12257.0,
          "std": 4244.7185903101245,
          "p10": 816.0,
          "p25": 11778.0,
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
          "mean": 0.8355952380952381,
          "median": 0.975,
          "std": 0.26829759926999525,
          "p10": 0.25,
          "p25": 0.825,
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
          "mean": 2.9993150200096093,
          "median": 2.9582212001550943,
          "std": 0.20587965593565022,
          "p10": 2.831575519917533,
          "p25": 2.9056413000216708,
          "p75": 3.0053547500865534,
          "p90": 3.2231882000807675,
          "min": 2.7887401001062244,
          "max": 3.913019699975848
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
          "mean": 2.9993150200096093,
          "median": 2.9582212001550943,
          "std": 0.20587965593565022,
          "p10": 2.831575519917533,
          "p25": 2.9056413000216708,
          "p75": 3.0053547500865534,
          "p90": 3.2231882000807675,
          "min": 2.7887401001062244,
          "max": 3.913019699975848
        },
        "training_seconds": {
          "n": 35,
          "mean": 2.794805134260761,
          "median": 2.7485572998411953,
          "std": 0.2044670791480285,
          "p10": 2.6144939198158683,
          "p25": 2.698520249919966,
          "p75": 2.8094383501447737,
          "p90": 3.017959560174495,
          "min": 2.5757035999558866,
          "max": 3.6926568001508713
        },
        "inference_seconds": {
          "n": 35,
          "mean": 0.09916900287249258,
          "median": 0.09552119998261333,
          "std": 0.011208793663152692,
          "p10": 0.0875161599367857,
          "p25": 0.08997990004718304,
          "p75": 0.10567520011682063,
          "p90": 0.11445325994864107,
          "min": 0.08351069991476834,
          "max": 0.12836530013009906
        },
        "peak_cpu_bytes": {
          "n": 35,
          "mean": 148966.65714285715,
          "median": 148003.0,
          "std": 3992.8130356698553,
          "p10": 146180.2,
          "p25": 146992.0,
          "p75": 150351.0,
          "p90": 152303.2,
          "min": 142184.0,
          "max": 166461.0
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
          "std": 2184.158983963139,
          "p10": 19466.4
```

## Record integrity issues

Total: 19
- E[236]: artifact hash mismatch: artifacts/mesh_no_memory/B_periodic/seed_712492992_v1/neural/manifest.json
- E[258]: artifact hash mismatch: artifacts/mesh_no_memory/B_periodic/seed_1105663743_v1/neural/manifest.json
- E[280]: artifact hash mismatch: artifacts/mesh_no_memory/B_periodic/seed_720106320_v1/neural/manifest.json
- E[302]: artifact hash mismatch: artifacts/mesh_no_memory/B_periodic/seed_921371275_v1/neural/manifest.json
- E[324]: artifact hash mismatch: artifacts/mesh_no_memory/B_periodic/seed_959138099_v1/neural/manifest.json
- E[346]: artifact hash mismatch: artifacts/mesh_no_memory/B_highdim/seed_712492992_v1/neural/manifest.json
- E[368]: artifact hash mismatch: artifacts/mesh_no_memory/B_highdim/seed_1105663743_v1/neural/manifest.json
- E[390]: artifact hash mismatch: artifacts/mesh_no_memory/B_highdim/seed_720106320_v1/neural/manifest.json
- E[412]: artifact hash mismatch: artifacts/mesh_no_memory/B_highdim/seed_921371275_v1/neural/manifest.json
- E[434]: artifact hash mismatch: artifacts/mesh_no_memory/B_highdim/seed_959138099_v1/neural/manifest.json
- E[456]: artifact hash mismatch: artifacts/mesh_no_memory/C_periodic/seed_712492992_v1/neural/manifest.json
- E[500]: artifact hash mismatch: artifacts/mesh_no_memory/C_periodic/seed_720106320_v1/neural/manifest.json
- E[522]: artifact hash mismatch: artifacts/mesh_no_memory/C_periodic/seed_921371275_v1/neural/manifest.json
- E[544]: artifact hash mismatch: artifacts/mesh_no_memory/C_periodic/seed_959138099_v1/neural/manifest.json
- E[566]: artifact hash mismatch: artifacts/mesh_no_memory/C_ternary_parity/seed_712492992_v1/neural/manifest.json
- E[588]: artifact hash mismatch: artifacts/mesh_no_memory/C_ternary_parity/seed_1105663743_v1/neural/manifest.json
- E[610]: artifact hash mismatch: artifacts/mesh_no_memory/C_ternary_parity/seed_720106320_v1/neural/manifest.json
- E[632]: artifact hash mismatch: artifacts/mesh_no_memory/C_ternary_parity/seed_921371275_v1/neural/manifest.json
- E[654]: artifact hash mismatch: artifacts/mesh_no_memory/C_ternary_parity/seed_959138099_v1/neural/manifest.json

