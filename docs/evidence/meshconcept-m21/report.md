# MeshConcept M2.1 — Micro-Model Reliability and Composition Diagnostics

- Protocol: `meshconcept-m21-v1` SHA-256 `238b84eee7e568f5e562c619e452a99972c31b1e882b47a36305f4c8936583fa`
- Formal protocol-compliant confirmation: **yes**
- Seeds: 42, 43, 44, 45, 46; confirmation dataset seeds: 20270101, 20270111
- Selected representation: `C1`; selected domain condition: `E0`
- Implementation commit: `2c92f5991e94fb004dd83afdd768d0cdd0626593`; device: cuda (NVIDIA GeForce GTX 1060)
- Phase 1 evidence is preserved unchanged under `docs/evidence/meshconcept-v01/`; this experiment does not reinterpret Phase 1 as a success.

## 1. Final decision

### **REVISE**

- Pre-registered decision-rule output: **PROCEED** (see post-hoc matched-training-examples qualification below; the final recommendation is **REVISE**).
- Pre-registered decision rule output: PROCEED (Gate C concept reliability/composition/retention passed and a pre-registered concept-sequence or concept-retention advantage of at least 5 percentage points was demonstrated against the strongest relevant learned baseline.; PROCEED only recommends review for M3 learned routing; M3 is not implemented or started automatically.)
- Post-hoc fairness qualification: joint dense concept baselines trained with matched per-concept training examples (8000 steps) reach 1.0000 on the seq5/seq10 metric versus mesh 1.0000 (mesh minus matched baseline 0.0000); the pre-registered >=5pp concept-sequence accuracy advantage does not survive matched training examples and was a comparator training-budget confound.
- Matched-example dense baselines require a larger estimated training FLOPs proxy than mesh (monolithic x10.0601, modular x2.3882); this training-compute efficiency signal was not a pre-registered Gate D threshold and requires a new protocol to confirm.
- Final research recommendation: REVISE with a narrowly defined follow-up (matched-example/compute concept baselines in a new frozen protocol; arithmetic Gate A/B reliability still failing). Do not start M3 learned routing.

The frozen pre-registered decision rule outputs **PROCEED**. The final recommendation is **REVISE** because the post-hoc matched-training-examples diagnostic below shows that the pre-registered Gate D accuracy advantage was caused by a comparator training-budget confound. PROCEED only recommends review for M3 learned routing; M3 is not implemented and was not started automatically.

| Gate | Satisfied | Observed criteria |
|---|---|---|
| Gate A — primitive reliability | no | add_sub_exact_min=0.9991 (>= 0.9900), mul_exact_min=0.3189 (>= 0.9500), comparisons_exact_min=0.9392 (>= 0.9900), other_ops_exact_min=0.9100 (>= 0.9900), division_mae_max=0.2086 (<= 0.1000), division_rmse_max=0.6404 (<= 0.2500) |
| Gate B — composition | no | held-out=0.5123 (>= 0.9500), improvement over Phase 1=0.1234 |
| Gate C — concept reliability/composition | yes | individual_transition_min=1.0000, seq5_heldout_min=1.0000, seq10_heldout_min=1.0000, frozen_checkpoints_unchanged=yes, isolated_performance_unchanged=0.0000 |
| Gate D — architectural advantage | yes | concept sequence=yes, concept retention=no, arithmetic composition=yes |

### 1.1 Post-hoc matched-training-examples qualification (not part of the frozen gate thresholds)

After the pre-registered result was observed, the joint dense concept baselines were retrained with 8000 optimizer steps (individual mesh concept budget 800 steps × 10 concepts) so each concept receives the same expected number of training examples as an independent concept model. This diagnostic qualifies the interpretation of Gate D; it does not alter the frozen protocol's pre-registered result.

| Arm (matched examples) | Baseline steps | Individual accuracy | seq5/seq10 final-state accuracy | Mesh − baseline | Positive fraction | Runs |
|---|---|---|---|---|---|---|
| monolithic | 8000 | 1.0000 | 1.0000 | 0.0000 | 0.00 | 10 |
| modular | 8000 | 1.0000 | 1.0000 | 0.0000 | 0.00 | 10 |
| mesh | 800 | 1.0000 | 1.0000 | reference | reference | 10 |

- Matched-baseline accuracy advantage survives: **no**. The pre-registered concept-sequence accuracy advantage does NOT survive matching per-concept training examples: the dense baselines reach the same accuracy as mesh. The pre-registered advantage is explained by the frozen comparator's smaller per-concept training budget. Under matched examples, mesh retains a training-compute (FLOP proxy) efficiency signal only.
- Estimated training FLOPs proxy (per confirmation run): mesh 24,537,907,200; matched monolithic 246,853,632,000 (×10.06 mesh); matched modular 58,601,472,000 (×2.39 mesh).

## 2. Stage A — Phase 1 reproduction (seed 42)

- Reproduced workspace: `outputs\meshconcept\m21\phase1_reproduction` (existing Phase 1 artifacts were not overwritten).
- Git commit: `c584c4eb52bbd5eba9e19d37a0a27fbb499a421a`; Python 3.12.0; PyTorch 2.7.1+cu118 (CUDA 11.8); GPU NVIDIA GeForce GTX 1060.
- Phase 1 protocol hash: `e17b629b34f998a676db0dbce7b4c6ce80611b4404e148733d81043a326977c2`; dataset fingerprints present: 10 primitives; runtime: 414.9 s.
- Reproduced within tolerance (1e-06): **yes**; max absolute difference: 0.0000; discrepancies: none.
- Mesh seed-42 checkpoint tensor state hashes equal to the recorded formal Phase 1 run: 10/10 primitives; weights-file byte hashes equal: 8/10 (manifest hashes include timestamps and are not compared; safetensors headers can differ while tensor content is identical).

## 3. Stage B — Primitive failure diagnostics (Phase 1 seed-42 models)

| Op | Train MAE | Val MAE | Test MAE | Extrap MAE | Test exact | Extrap exact | Bias (test) | Max |err| (test) | Non-finite | Suspected causes |
|---|---|---|---|---|---|---|---|---|---|---|
| add | 0.1384 | 0.1376 | 0.1422 | 0.3981 | 1.0000 | 0.6420 | -0.0208 | 0.4371 | 0.0000 | numerical_representation_or_extrapolation_limitation |
| sub | 0.1524 | 0.1440 | 0.1581 | 0.3511 | 1.0000 | 0.7400 | -0.0653 | 0.4862 | 0.0000 | numerical_representation_or_extrapolation_limitation |
| mul | 7.0300 | 5.9788 | 6.2312 | 68.3410 | 0.0180 | 0.0060 | 0.1671 | 34.5147 | 0.0000 | underfitting_or_insufficient_capacity_or_optimization, numerical_representation_or_extrapolation_limitation |
| div | 0.4844 | 0.3487 | 0.7867 | 1.6598 | 0.6857 | 0.2420 | -0.2582 | 8.6474 | 0.0000 | underfitting_or_insufficient_capacity_or_optimization, numerical_representation_or_extrapolation_limitation |
| min | 0.1842 | 0.2073 | 0.1709 | 0.6392 | 0.9640 | 0.4720 | -0.0350 | 0.7702 | 0.0000 | numerical_representation_or_extrapolation_limitation |
| max | 0.2224 | 0.2689 | 0.2519 | 0.7017 | 0.8829 | 0.4180 | 0.0605 | 0.9924 | 0.0000 | underfitting_or_insufficient_capacity_or_optimization, numerical_representation_or_extrapolation_limitation |
| gt | 0.0891 | 0.1151 | 0.1130 | 0.2543 | 0.9730 | 0.8700 | 0.0112 | 0.6275 | 0.0000 | no_major_axis_flagged_within_this_diagnostic_budget |
| lt | 0.0567 | 0.0439 | 0.0515 | 0.1325 | 1.0000 | 0.9980 | 0.0010 | 0.3323 | 0.0000 | no_major_axis_flagged_within_this_diagnostic_budget |
| abs | 0.2252 | 0.3193 | 0.3940 | 0.7809 | 0.8000 | 0.3160 | 0.2946 | 1.0457 | 0.0000 | in_domain_generalization_gap, numerical_representation_or_extrapolation_limitation |
| neg | 0.1926 | 0.2258 | 0.3294 | 0.7217 | 0.8000 | 0.2540 | 0.0648 | 0.5160 | 0.0000 | numerical_representation_or_extrapolation_limitation |

Objective/interface ablation (subset add/sub/mul, reference 16×2 ReLU, 1000 steps):
| Op | Variant | Params | In | Out | Test MAE | Test exact | Extrap exact |
|---|---|---|---|---|---|---|---|
| add | C0 | 552 | 8 | 8 | 0.1566 | 0.9820 | 0.6360 |
| add | C0s | 433 | 8 | 1 | 0.2248 | 0.9279 | 0.6780 |
| add | C2 | 337 | 2 | 1 | 0.1363 | 0.9910 | 0.6400 |
| sub | C0 | 552 | 8 | 8 | 0.1510 | 1.0000 | 0.6360 |
| sub | C0s | 433 | 8 | 1 | 0.1567 | 0.9820 | 0.6360 |
| sub | C2 | 337 | 2 | 1 | 0.2444 | 0.9189 | 0.4400 |
| mul | C0 | 552 | 8 | 8 | 6.0454 | 0.0360 | 0.0040 |
| mul | C0s | 433 | 8 | 1 | 6.3534 | 0.0541 | 0.0060 |
| mul | C2 | 337 | 2 | 1 | 6.1811 | 0.0721 | 0.0040 |

Diagnostic plots (31 SVG files) are stored in `plots/`: learning curves, error by operand magnitude, prediction-vs-target scatter per primitive, and a primitive exact-match summary.

## 4. Stage C — Representation experiments

Screening (seed 42, dev dataset, 1000 steps, validation-only selection): selected `C1`; selection rule: highest mean validation exact-match across the 10 primitives (ties broken by representation order in the protocol).
| Rep | Val exact | Test exact | Add/Sub | Mul | Comparisons | Extrap exact | Mean params | Encode+decode ms/sample | Train s |
|---|---|---|---|---|---|---|---|---|---|
| C0 | 0.8322 | 0.8215 | 1.0000 | 0.0090 | 0.9865 | 0.5068 | 552 | 0.00573 | 23.7 |
| C0s | 0.8353 | 0.8139 | 0.9910 | 0.0090 | 0.9910 | 0.5342 | 433 | 0.00484 | 23.9 |
| C1 | 0.8459 | 0.8435 | 0.9054 | 0.1351 | 0.9955 | 0.4076 | 552 | 0.00633 | 23.5 |
| C2 | 0.8350 | 0.8415 | 0.9865 | 0.0631 | 1.0000 | 0.5790 | 334 | 0.00467 | 24.0 |
| C3 | 0.3224 | 0.3269 | 0.0495 | 0.1351 | 0.7162 | 0.2138 | 1,799 | 0.01702 | 40.0 |
| C4 | 0.3555 | 0.3493 | 0.1577 | 0.0901 | 0.9910 | 0.2952 | 3,734 | 0.00593 | 23.7 |

Confirmation on independent datasets and five seeds (paired unit = dataset × seed):

| Rep | Test exact | Add/Sub | Mul | Comparisons | Extrap exact | Test MAE | Train s |
|---|---|---|---|---|---|---|---|
| C0 | 0.8207 | 0.9716 | 0.0577 | 0.9995 | 0.5079 | 0.8043 | 237.7 |
| C1 | 0.7945 | 0.9149 | 0.1135 | 0.9991 | 0.3821 | 0.5969 | 236.6 |

C3/C4 are bounded discrete representations: C4 covers integers [-100, 100] and C3 covers integers [-999, 999]; fractional targets are rounded before digit/integer encoding and their raw-sample MAE is reported alongside rounded exact-match. C4 out-of-vocabulary extrapolation targets are counted as wrong and their fraction is recorded; rounded division accuracy is not treated as numerical correctness.

## 5. Stage D — Capacity and training sweep

Screening: representation `C1`, 400 steps, seed 42; staged search D1 capacity (70 runs), D2 layers × activations (90 runs; selected L2_relu), D3 losses (30 runs).
| Op | Target budget | Actual params | Selected config | Dev reliable? | Confirmed exact | Test MAE | Test RMSE | Extrap exact | Train s |
|---|---|---|---|---|---|---|---|---|---|
| add | 1000 | 1016 | h=24,L=2,gelu,mse | yes | 0.9982 ± 0.0038 | 0.0648 ± 0.0155 | 0.0859 ± 0.0218 | 0.6000 ± 0.1506 | 2.38 |
| sub | 1000 | 1016 | h=24,L=2,gelu,mse | yes | 1.0000 ± 0.0000 | 0.0530 ± 0.0162 | 0.0680 ± 0.0196 | 0.6302 ± 0.1595 | 2.39 |
| mul | 1000 | 1016 | h=24,L=2,silu,mse | no | 0.3189 ± 0.0713 | 0.9522 ± 0.1612 | 1.3014 ± 0.2320 | 0.0340 ± 0.0183 | 2.40 |
| div | 10000 | 9927 | h=91,L=2,relu,mse | no | 0.8743 ± 0.0214 | 0.2086 ± 0.0179 | 0.6404 ± 0.0311 | 0.6802 ± 0.0484 | 2.42 |
| min | 5000 | 4968 | h=62,L=2,relu,mse | no | 1.0000 ± 0.0000 | 0.0566 ± 0.0138 | 0.0793 ± 0.0180 | 0.5272 ± 0.0281 | 2.43 |
| max | 5000 | 4968 | h=62,L=2,relu,mse | no | 1.0000 ± 0.0000 | 0.0525 ± 0.0057 | 0.0705 ± 0.0082 | 0.5392 ± 0.0662 | 2.38 |
| gt | 500 | 503 | h=15,L=2,relu,mse | yes | 0.9964 ± 0.0047 | 0.0882 ± 0.0300 | 0.1428 ± 0.0367 | 0.9668 ± 0.0276 | 2.39 |
| lt | 100 | 96 | h=4,L=2,relu,mse | no | 0.8820 ± 0.2305 | 0.2514 ± 0.1401 | 0.2880 ± 0.1199 | 0.7856 ± 0.1813 | 2.40 |
| abs | 2500 | 2528 | h=42,L=2,relu,mse | yes | 0.9000 ± 0.1054 | 0.1672 ± 0.0963 | 0.2631 ± 0.1757 | 0.1206 ± 0.0952 | 2.42 |
| neg | 500 | 503 | h=15,L=2,relu,mse | yes | 0.7400 ± 0.0966 | 0.4724 ± 0.1364 | 0.7196 ± 0.1993 | 0.0238 ± 0.0335 | 2.39 |

Confirmation uses the frozen selected configuration per capability with five model seeds on independent confirmation datasets. Actual parameter counts are reported (not assumed exact matches); training compute is the measured wall time and the `6 * params * examples` proxy recorded in `capacity_results.json`.

## 6. Stage E — Intermediate-domain compatibility

Development selection chose `E0` (rule: highest development held-out composition exact-match; ties prefer E0).
Development (seed 42, dev dataset):

| Condition | Held-out comp | Observed combos | Unseen combos | Unseen structures | Fractional leaf | Out-of-domain intermediate |
|---|---|---|---|---|---|---|
| E0 | 0.5878 | 0.6533 | 0.7933 | 0.3167 | 0.8518 | 0.3512 |
| E1 | 0.5322 | 0.5367 | 0.7200 | 0.3400 | 0.7790 | 0.5741 |
| E2 | 0.5333 | 0.6133 | 0.7267 | 0.2600 | 0.8214 | 0.3799 |

Confirmation on independent datasets × five seeds (mean ± std across runs; `n/a` = category absent):

| Condition | Held-out comp | Observed | Unseen combos | Unseen struct | Comp extrap | Wide leaf | Far leaf | Fractional leaf | In-domain intermed | Out-of-domain intermed | Fractional intermed | Depth 2 | Depth 3 | Depth 4 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| E0 | 0.5123 ± 0.0279 | 0.5777 ± 0.0377 | 0.6930 ± 0.0679 | 0.2663 ± 0.0287 | 0.0663 ± 0.0232 | 0.4903 | 0.2718 | 0.8280 | 0.8968 | 0.3104 | 0.9309 | 0.5813 ± 0.0265 | 0.4517 ± 0.0253 | 0.2730 ± 0.0361 |
| E1 | 0.4786 ± 0.0466 | 0.5120 ± 0.0468 | 0.6650 ± 0.0705 | 0.2587 ± 0.0543 | 0.0887 ± 0.0128 | 0.8553 | 0.5168 | 0.7631 | 0.8665 | 0.5335 | 0.9123 | 0.6293 ± 0.0478 | 0.4237 ± 0.0442 | 0.2580 ± 0.0605 |
| E2 | 0.5393 ± 0.0399 | 0.6603 ± 0.0299 | 0.6917 ± 0.0622 | 0.2660 ± 0.0482 | 0.1147 ± 0.0233 | 0.5261 | 0.3030 | 0.8093 | 0.8872 | 0.3488 | 0.9281 | 0.5830 ± 0.0360 | 0.4480 ± 0.0396 | 0.2677 ± 0.0428 |

- E1_vs_E0: heldout_composition_exact_match=-0.0338, comp_unseen_structures=-0.0077, mean_far_extrapolation_exact_match=0.2449, mean_fractional_leaf_exact_match=-0.0649, mean_out_of_domain_intermediate_exact_match=0.2231
- E2_vs_E0: heldout_composition_exact_match=0.0270, comp_unseen_structures=-0.0003, mean_far_extrapolation_exact_match=0.0312, mean_fractional_leaf_exact_match=-0.0187, mean_out_of_domain_intermediate_exact_match=0.0384

Leakage checks (overlap of training operands with leaf evaluation suites; first confirmation dataset): {'E0': 0, 'E1': 0, 'E2': 0}. E2 supplementary operands are generated only from the four training-only composition templates with leaf values drawn from training splits and are filtered against all evaluation operand pools; held-out structures and test operands are not used for training. `gt`/`lt` receive no E2 supplementary examples because they do not appear in the training-only templates.

## 7. Stage F — Error propagation diagnostics

Depth-family accuracy on in-domain operands (mean ± std across confirmed model runs for F0/F1; F4 is deterministic symbolic execution):

| Depth | F0 fully learned | F1 perfect inputs | F4 fully symbolic | F0 MAE | F1 MAE |
|---|---|---|---|---|---|
| 1 | 0.8936 ± 0.0276 | 0.8936 ± 0.0276 | 1.0000 ± 0.0000 | 0.1911 ± 0.0325 | 0.1911 ± 0.0325 |
| 2 | 0.7320 ± 0.0636 | 0.7510 ± 0.0750 | 1.0000 ± 0.0000 | 0.7769 ± 0.1726 | 0.7342 ± 0.1612 |
| 3 | 0.8020 ± 0.0545 | 0.8540 ± 0.0190 | 1.0000 ± 0.0000 | 1.4539 ± 0.3340 | 1.2213 ± 0.3736 |
| 4 | 0.6160 ± 0.0417 | 0.6760 ± 0.0484 | 1.0000 ± 0.0000 | 3.0633 ± 0.4031 | 1.9009 ± 0.4590 |
| 5 | 0.8110 ± 0.0409 | 0.8490 ± 0.0321 | 1.0000 ± 0.0000 | 1.0588 ± 0.2622 | 0.9500 ± 0.2716 |
| 8 | 0.8170 ± 0.0497 | 0.8760 ± 0.0246 | 1.0000 ± 0.0000 | 0.8218 ± 0.3916 | 0.7472 ± 0.4260 |
| 10 | 0.8180 ± 0.0418 | 0.8470 ± 0.0365 | 1.0000 ± 0.0000 | 0.9066 ± 0.4251 | 0.8371 ± 0.3782 |

Operation-level attribution (mean over depths):

| Op | F2 only-this-op-learned exact | F3 fix-this-op improvement | Node MAE F0 | Node MAE F1 perfect inputs | Node error removed by perfect inputs |
|---|---|---|---|---|---|
| add | 0.9871 | 0.0309 | 0.1900 | 0.0560 | 0.1340 |
| sub | 0.9907 | 0.0302 | 0.1165 | 0.0486 | 0.0679 |
| mul | 0.8801 | 0.0765 | 1.9728 | 1.4935 | 0.4793 |
| div | 0.9881 | 0.0328 | 0.0981 | 0.0908 | 0.0072 |
| min | 0.9850 | 0.0302 | 0.0875 | 0.0625 | 0.0250 |
| max | 0.9186 | 0.0631 | 3.8442 | 3.5145 | 0.3297 |
| gt | 0.9907 | 0.0231 | 0.1080 | 0.1061 | 0.0019 |
| lt | 0.9436 | 0.0273 | 0.2802 | 0.3280 | -0.0479 |
| abs | 0.9904 | 0.0326 | 0.1169 | 0.0698 | 0.0471 |
| neg | 0.9736 | 0.0323 | 3.9517 | 2.4888 | 1.4629 |

Ranking by fixing-symbolic benefit: mul, max, div, abs, neg, add, sub, min, lt, gt; ranking by node error: neg, max, mul, lt, add, abs, sub, gt, div, min.

F5 single-operation noise amplification ratio (mean output error / expected input perturbation) by injected operand-noise std:

| Op | Amplification by noise level |
|---|---|
| add | 0.01:0.77 0.05:0.81 0.1:0.82 0.25:0.82 0.5:0.81 |
| sub | 0.01:0.78 0.05:0.74 0.1:0.80 0.25:0.79 0.5:0.78 |
| mul | 0.01:9.11 0.05:9.10 0.1:8.96 0.25:9.17 0.5:9.28 |
| div | 0.01:0.55 0.05:0.49 0.1:0.66 0.25:0.55 0.5:0.40 |
| min | 0.01:0.58 0.05:0.55 0.1:0.56 0.25:0.60 0.5:0.56 |
| max | 0.01:0.57 0.05:0.56 0.1:0.58 0.25:0.57 0.5:0.58 |
| gt | 0.01:0.46 0.05:0.16 0.1:0.03 0.25:0.03 0.5:0.01 |
| lt | 0.01:0.58 0.05:0.14 0.1:0.08 0.25:0.04 0.5:0.03 |
| abs | 0.01:0.85 0.05:0.84 0.1:0.78 0.25:0.84 0.5:0.80 |
| neg | 0.01:0.82 0.05:0.83 0.1:0.81 0.25:0.81 0.5:0.83 |

F5 symbolic noise injected into all non-root intermediate values; final MAE by depth and noise level:

| Depth | Final MAE by noise level |
|---|---|
| 1 | 0.01:0.0000 0.05:0.0000 0.1:0.0000 0.25:0.0000 0.5:0.0000 |
| 2 | 0.01:0.0336 0.05:0.0880 0.1:0.1560 0.25:0.3601 0.5:0.7002 |
| 3 | 0.01:0.0200 0.05:0.0598 0.1:0.1095 0.25:0.2588 0.5:0.5029 |
| 4 | 0.01:0.0215 0.05:0.1076 0.1:0.2152 0.25:0.5469 0.5:1.1139 |
| 5 | 0.01:0.0383 0.05:0.0677 0.1:0.1045 0.25:0.2083 0.5:0.3661 |
| 8 | 0.01:0.0364 0.05:0.0821 0.1:0.1391 0.25:0.3103 0.5:0.6108 |
| 10 | 0.01:0.0086 0.05:0.0380 0.1:0.0748 0.25:0.1852 0.5:0.3817 |

F2/F3 symbolic interventions and F4 are diagnostic controls only and are never counted as learned MeshConcept capabilities. F2/F3 attribution uses the frozen model seed 42 across the confirmation datasets to bound compute; F0/F1/F4 use all five seeds.

## 8. Stage G — Discrete concept prediction (NCM-inspired, not published NCM)

Synthetic 7-variable discrete state world with 10 manually named deterministic concept transitions; all variables are observable; no hidden simulator variables are provided as inputs.

Valid observable states: 5544; old concepts: heating, cooling, melting, freezing, movement; new concepts: collision, breaking, opening, closing, containment. Concept capabilities are manually assigned names, not emergent concepts; oracle routing is used. The simulator generates training targets only; learned inference never calls simulator rules to obtain predictions.

G2 joint baselines (mean ± std across confirmation runs):

| Arm | Individual transitions | 5-step final state | 8-step final state | 10-step final state | Unseen combinations | Unseen initial states | 5-step step accuracy | 5-step invalid-state freq |
|---|---|---|---|---|---|---|---|---|
| mesh | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| monolithic | 0.9389 ± 0.0021 | 0.7527 ± 0.0099 | 0.7095 ± 0.0602 | 0.6383 ± 0.0150 | 0.7847 ± 0.0117 | 0.7613 ± 0.0050 | 0.8397 ± 0.0111 | 0.0000 ± 0.0000 |
| modular | 0.9436 ± 0.0018 | 0.7583 ± 0.0213 | 0.6750 ± 0.0208 | 0.6297 ± 0.0117 | 0.7847 ± 0.0091 | 0.7500 ± 0.0179 | 0.8439 ± 0.0175 | 0.0000 ± 0.0000 |
| symbolic | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 0.0000 ± 0.0000 |

G3 concept retention:
| Arm | Old before | Old after | Old retention | New accuracy | Mixed sequence final state | Mixed step target accuracy | Frozen unchanged | Isolated unchanged | Param growth | Total params | New-stage steps |
|---|---|---|---|---|---|---|---|---|---|---|---|
| mesh | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | yes | yes | 9,935 ± 0 | 19,969 ± 0 | 4000.0000 ± 0.0000 |
| monolithic_sequential | 0.8906 ± 0.0025 | 0.8563 ± 0.0026 | 0.9656 ± 0.0013 | 0.9925 ± 0.0020 | 0.6723 ± 0.0259 | 0.9210 ± 0.0063 | no | no | 0 ± 0 | 20,089 ± 0 | 1000.0000 ± 0.0000 |
| monolithic_replay | 0.8906 ± 0.0025 | 0.9998 ± 0.0003 | 1.2395 ± 0.0121 | 0.9911 ± 0.0012 | 0.9863 ± 0.0040 | 0.9970 ± 0.0010 | no | no | 0 ± 0 | 20,089 ± 0 | 1000.0000 ± 0.0000 |
| modular_frozen_experts | 0.8974 ± 0.0131 | 0.8974 ± 0.0131 | 1.0000 ± 0.0000 | 0.7686 ± 0.0432 | 0.4993 ± 0.0482 | 0.8447 ± 0.0253 | yes | yes | 8,175 ± 0 | 8,175 ± 0 | 1000.0000 ± 0.0000 |

G4 training compute (mean per confirmation run):

| Arm | Total params | Mean active params/step | Estimated training FLOPs proxy |
|---|---|---|---|
| mesh | 19,969 | 1996.9 | 24,537,907,200 |
| monolithic | 20,089 | 20089.0 | 30,856,704,000 |
| modular | 19,579 | 4769.0 | 7,325,184,000 |

Sequence inference cost (10-step held-out suite; encoding, routing and model execution are included in measured latency):

| Arm | Latency ms/sequence | Latency ms/step | Mean active params/step | Activated parameter work/sequence |
|---|---|---|---|---|
| mesh | 0.26 | 0.026 | 1996.8 | 19,968 |
| monolithic | 0.06 | 0.006 | 20089.0 | 200,890 |
| modular | 0.21 | 0.021 | 4769.4 | 47,694 |
| symbolic | 0.00 | 0.000 | 0.0 | 0 |

## 9. Architectural advantage (Gate D) and baseline comparison

- Concept sequence advantage (frozen protocol comparator): mesh 1.0000 vs `monolithic` 0.6955; improvement 0.3045; positive paired fraction 1.00; satisfied: yes. **Qualified by Section 1.1:** this pre-registered accuracy advantage does not survive matched per-concept training examples.
- Concept retention advantage: mesh 1.0000 vs `monolithic_replay` 1.2395; improvement -0.2395; positive paired fraction 0.00; satisfied: no. Mixed-sequence final-state accuracy by arm: {'mesh': '1.0000', 'monolithic_sequential': '0.6723', 'monolithic_replay': '0.9863', 'modular_frozen_experts': '0.4993'}.
- Arithmetic composition advantage (reference-only comparator from Phase 1 recorded evidence, not a matched M2.1 baseline run): mesh 0.5123 vs `modular_matched_examples` 0.3760; improvement 0.1363; satisfied: yes.
- Active-parameter observation (structural): mesh mean active params/call 2654.1, total across primitives 26541; fraction of Phase 1 monolithic active parameters 0.4750; total-budget ratio vs Phase 1 monolithic 4.7496. This is a structural observation, not an accuracy advantage.
- Phase 1 recorded arithmetic baselines (preserved, not rerun with M2.1 representation/config): monolithic held-out composition 0.0422, modular 0.2658, modular_matched_examples 0.3760, mesh 0.3889. M2.1 confirmation reports the selected-configuration mesh result only for arithmetic composition; the retained Phase 1 evidence remains the matched five-seed comparison for those baselines.
- Symbolic execution is a correctness reference and is excluded from learned baseline advantage claims.

## 10. Answers to the ten research questions (measured evidence)

1. **Why did multiplication perform poorly?** On the Phase 1 seed-42 model, multiplication had train MAE 7.0300, validation MAE 5.9788, held-out test MAE 6.2312 and test exact-match 0.0180, with extrapolation MAE 68.3410. Objective ablation (add/sub/mul) test MAE C0 vs C0s vs C2: mul 6.0454 / 6.3534 / 6.1811. The evidence points to underfitting/optimization on raw MSE targets with large output dynamic range (and a large extrapolation gap), not solely to unused input/output slots. See the per-op diagnostic table and `primitive_diagnostics.json`.
2. **What is the minimum reliable model size per capability?** Development screening found configurations meeting the validation reliability threshold for: add:1016 params, sub:1016 params, gt:503 params, abs:2528 params, neg:503 params. For capabilities with no passing configuration the frozen selection is the best-validation fallback, **not** a reliable size: mul:1016 params, div:9927 params, min:4968 params, max:4968 params, lt:96 params. Confirmation Gate A results (above) show which capabilities remained reliable on independent data.
3. **Does normalization materially improve performance?** In development screening, selected `C1` had mean validation exact-match 0.8459 and test MAE 0.5953; C0 control had validation exact-match 0.8322 and test MAE 0.8526. Confirmation paired results are in `representation_results.json` (C1 vs C0).
4. **Does intermediate-domain coverage improve composition?** Confirmation held-out composition exact-match was E0 0.5123, E1 0.4786, E2 0.5393; E2-E0 improvement 0.0270. Fractional/out-of-domain intermediate breakdown is in the Stage E table.
5. **How much failure is attributable to accumulated errors?** On the propagation depth suites, fully learned F0 mean-depth exact-match was 0.7842 while F1 (perfect intermediate inputs to every model) reached 0.8209. Per-operation F3 fix benefits and node-error differences rank the dominant contributors in Stage F; F2/F3/F4 are diagnostic only.
6. **Can independent concept models compose more reliably than arithmetic models?** On the synthetic concept task, independent mesh models achieved individual transition accuracy 1.0000, 5-step final-state accuracy 1.0000, 10-step final-state accuracy 1.0000 (Gate C satisfied: yes). Arithmetic held-out composition accuracy was 0.5123. The concept task is a discrete, fully observable synthetic world and is not directly comparable to continuous arithmetic; it shows only that discrete concept transitions compose more reliably in this synthetic setting.
7. **Does MeshConcept outperform conventional modular networks?** By the frozen protocol comparator: mesh 1.0000 vs `monolithic` 0.6955 (difference 0.3045; satisfied yes). **Post-hoc matched-examples check:** the dense baselines trained with 8000 steps reach 1.0000 vs mesh 1.0000 (mesh difference 0.0000); the concept-sequence accuracy advantage does **not** survive matched per-concept training examples (survives: no). At matched accuracy, dense baselines required a larger estimated training FLOPs proxy (monolithic ×10.06, modular ×2.39 mesh), an unregistered compute-efficiency signal only. On concept retention: mesh 1.0000 vs strongest of sequential/replay/frozen-modular `monolithic_replay` 1.2395 (difference -0.2395, satisfied no). Arithmetic composition vs the recorded Phase 1 modular baseline improvement is 0.1363 (reference-only comparator; satisfied yes).
8. **Does independent training provide benefits beyond freezing experts?** The frozen-modular-experts retention baseline achieved old-capability retention 1.0000 and mixed-sequence final-state accuracy 0.4993, versus mesh retention 1.0000 and mixed-sequence accuracy 1.0000. Any claimed advantage must clear the Gate D thresholds; the measured comparison is reported in `confirmation_results.json`.
9. **What are the computational costs?** Recorded aggregate resource usage is in `resource_usage.json` (wall seconds, GPU hours, peak GPU/CPU memory, training examples and FLOP proxy per stage). Concept mesh training used estimated FLOPs proxy 24,537,907,200 per run; per-sequence latency and active parameter work are in the Stage G table. Arithmetic primitive encode/decode costs are included in `representation_results.json`.
10. **Is there sufficient evidence to proceed to learned routing?** The final research decision is **REVISE** (pre-registered decision-rule output: **PROCEED**, qualified by the post-hoc matched-training-examples diagnostic). Pre-registered Gate D advantage satisfied: yes; Gate C satisfied: yes; Gate A satisfied: no; Gate B satisfied: no. M3 learned routing must not be started automatically; review the unresolved issues below.

## 11. Observed failures, negative results and unresolved issues

- Gate A primitive reliability failed: mul_exact_min=0.3189 vs 0.9500; comparisons_exact_min=0.9392 vs 0.9900; other_ops_exact_min=0.9100 vs 0.9900; division_mae_max=0.2086 vs 0.1000; division_rmse_max=0.6404 vs 0.2500
- Gate B held-out composition accuracy 0.5123 below 0.9500; improvement over Phase 1 0.1234.
- Training-budget confound in the pre-registered concept-sequence advantage: with matched per-concept examples (8000 baseline steps) the strongest dense baseline reaches 1.0000 vs mesh 1.0000; the accuracy advantage disappears. Only a training-FLOPs-proxy efficiency signal remains, which was not a pre-registered Gate D criterion.
- Domain condition `E1` did not improve held-out composition over E0 (change -0.0338).
- The synthetic concept task uses manually named, deterministic rules in a fully observable 7-variable world; it is NCM-inspired only and is not an implementation of published Next Concept Modeling. High concept accuracy does not establish realistic-physics or open-ended concept understanding.
- Dense concept baselines and mesh have different parameter/active-parameter budgets; the pre-registered concept comparison did not match training examples per concept (see Section 1.1). The post-hoc matched-examples diagnostic matches expected per-concept examples and uses the 6*params*examples FLOPs proxy; it is not a measured-hardware-FLOPs or wall-clock-matched comparison.
- Arithmetic baseline comparisons use the preserved Phase 1 baselines where M2.1 did not rerun them with the selected representation; arithmetic advantage comparisons using those numbers are labelled reference-only.
- Deep expression targets can grow very large and noise amplification is operation- and magnitude-dependent; F5 injects absolute Gaussian noise and is a controlled diagnostic, not a calibrated model of micro-model error.
- All results are limited to the configured compute budget, architecture families and synthetic domains; no claim is made for natural language, RL, JEPA, recursive self-improvement, NCM or large-scale sparse activation.

## 12. Reproduction and artifacts

```powershell
# development screening (seed 42, dev dataset) and frozen protocol creation
.venv\Scripts\seedcode.exe mesh research-m21 --device cuda --max-hours 8 --output outputs/meshconcept/m21 --stage development
# formal confirmation using configs/meshconcept/m21_protocol_v1.json
.venv\Scripts\seedcode.exe mesh research-m21 --device cuda --max-hours 8 --output outputs/meshconcept/m21 --stage all
# CPU smoke test exercising every experimental path with minimal compute
.venv\Scripts\seedcode.exe mesh research-m21 --device cpu --max-hours 1 --output outputs/meshconcept/m21_smoke --smoke
```

Artifacts in this directory: `protocol.json`, `environment.json`, `phase1_reproduction.json`, `primitive_diagnostics.json`, `representation_results.json`, `capacity_results.json`, `domain_results.json`, `propagation_results.json`, `concept_results.json`, `retention_results.json`, `baseline_comparison.json`, `confirmation_results.json`, `resource_usage.json`, `dataset_manifest.json`, `results.csv`, `report.md`, `models/`, `traces/`, `plots/`.

Resource usage summary (measured):

- Wall time: 6055.7 s (1.68 GPU-hours); budget max 8.0000 h.
- Peak CUDA allocated: 27.2 MB; training steps: 1280600; training examples: 330393600; estimated FLOPs proxy: 8,285,783,961,600.

**Stop after M2.1 and await independent review. Do not merge into `main`. Do not start M3 learned routing automatically.**
