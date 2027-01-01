# MeshConcept Phase 1 research report — meshconcept-phase1-v1

- Protocol SHA-256: `e17b629b34f998a676db0dbce7b4c6ce80611b4404e148733d81043a326977c2`
- Formal protocol-compliant run: **yes**
- Seeds: 42, 43, 44, 45, 46
- Protocol settings: steps per primitive/micro-model 1000; composition fine-tuning steps (dense baselines) 250; batch size 256; seeds 42, 43, 44, 45, 46
- Effective run settings: steps 1000; composition steps 250; batch size 256; seeds 42, 43, 44, 45, 46
- Device: cuda (NVIDIA GeForce GTX 1060)
- Implementation commit: `f678d1ebd7d0517527ed68122993a5501580eaad`
- Generated at: 2026-12-31T23:46:36+00:00

## 1. Research hypothesis

Can intelligence, learning and generalization emerge from the composition of independently trained miniature neural networks, each owning its own weights and communicating through standardized numerical interfaces, rather than from a single monolithic network? Phase 1 tests whether independent micro-models provide a measurable advantage in compositional generalization, knowledge retention, or parameter efficiency while matching a single-network baseline on primitive accuracy. A negative result is an acceptable outcome and is reported without post-hoc criterion changes.

## 2. Experimental methodology

- **Micro-model architecture (reference):** 8 -> 16 -> 16 -> 8 MLP with ReLU, 552 trainable parameters, independent weights per model. Input vector slot 0/1 hold operands; output vector slot 0 holds the result. No normalization (identity rule).
- **Primitive capabilities (M0):** add, sub, mul, div (|b| >= 1), min, max, gt, lt, abs, neg. Capabilities are assigned manually; no emergent specialization is claimed.
- **Numerical domain:** integer operands in [-10, 10]; extrapolation operands in [-20, 20] with at least one used operand outside the training range. Exact-match uses round-half-away-from-zero. Expression division requires |denominator| >= 0.5.
- **Splits:** deterministic complete-grid partition per primitive: 60% train, 15% validation, 25% held-out test; extrapolation pairs are drawn disjointly from the wider range. Validation selects the best checkpoint; held-out test data is never used for selection or tuning.
- **Seeds:** five model/order seeds (42–46) sharing the same frozen datasets and evaluation suites; every arm is paired by seed.
- **MeshConcept arm:** each of the 10 micro-models is trained independently on its own primitive data only. Evaluation uses deterministic **oracle routing** through explicit DAGs; this is an oracle-routing control, not learned routing or evidence of learned reasoning. Composition examples are never shown to mesh micro-models.
- **M1 communication:** deterministic graphs Add->Multiply, Subtract->Absolute, Multiply->Greater-than and the full diamond (Add/Sub)->Multiply; intermediate outputs, activated models, messages and latency are traced.
- **M2 compositional generalization:** programmatically generated expression suites separate previously observed op combinations (the four dense-baseline training templates, fresh operands), unseen op combinations, unseen expression structures, expression depth 2–4, numerical range (in-domain vs extrapolation) and number of activated models. Test expression structures are excluded from composition training.
- **Dense composition training:** Baselines A and D receive extra unrolled oracle-routed fine-tuning on the four `COMPOSITION_TRAIN_TEMPLATES` with fresh in-domain operands only; MeshConcept receives no composition training.
- **Training budget conditions:** each mesh micro-model and each primary dense arm receives the same number of optimizer steps per model (matched per-model steps). Because dense baselines mix all operations, they see fewer examples per operation; the `*_matched_examples` arms train dense baselines for 10x primitive steps and 10x composition steps to match per-operation examples at higher compute. These are separate, explicitly labelled comparison conditions and are not treated as equivalent.
- **Retention experiment:** five old capabilities (add, sub, mul, abs, neg) are trained first; five new capabilities (div, min, max, gt, lt) are then introduced. MeshConcept freezes old checkpoints, trains only new micro-models and re-evaluates old capabilities plus the `retention_combined` suite that mixes old and new operations. Monolithic sequential fine-tuning without replay and with 50/50 replay (same new examples plus equal replay examples per step) are compared, including matched-example variants.

## 3. Baseline configurations

| System | Architecture | Total params | Active params/call | Training data |
|---|---|---|---|---|
| A — Monolithic MLP (`monolithic`) | 18->62->62->8, ReLU, op one-hot input, oracle op id | 5,588 | 5,588 | primitives + composition fine-tune |
| D — Shared trunk + expert heads (`modular`) | 8->16->16 shared trunk + 10 heads 16->20->8, oracle head | 5,496 | 924 | primitives + composition fine-tune |
| B — MeshConcept (`mesh`) | 10 independent 8->16->16->8 MLPs (552 params each), oracle routing | 5,520 | 552 | primitives only (no composition training) |
| C — Symbolic execution (`symbolic`) | Exact deterministic arithmetic (correctness reference, not learned) | 0 | 0 | none (not a learned system) |

Additional controls: `monolithic_no_composition` / `modular_no_composition` are snapshots before composition fine-tuning; `monolithic_matched_examples` / `modular_matched_examples` use the matched-examples budget. The monolithic network is the mandatory Baseline A; the shared-trunk MoE is the mandatory conventional modular Baseline D; symbolic execution is Baseline C and is never presented as learned intelligence.

Symbolic correctness reference: held-out primitive exact-match 1.0000, mean held-out composition exact-match 1.0000; dataset target verification fraction 1.0000.

## 4. Results

All values are mean ± sample standard deviation across the five seeds unless noted. `n/a` means the metric is unavailable or undefined; no values are fabricated.

### 4.1 M0 — Independent primitive micro-models / dense baselines

| Arm | Add/Sub in-domain exact | All primitives exact | Primitive MAE | Primitive test loss (MSE) | Extrapolation exact | Generalization gap |
|---|---|---|---|---|---|---|
| mesh | 0.9730 ± 0.0290 | 0.8210 ± 0.0103 | 0.8025 ± 0.0440 | 5.8352 ± 0.4684 | 0.5270 ± 0.0360 | 0.2940 ± 0.0324 |
| monolithic | 0.1027 ± 0.0237 | 0.1032 ± 0.0322 | 3.5065 ± 0.2000 | 32.2135 ± 1.7344 | 0.0237 ± 0.0079 | 0.0795 ± 0.0334 |
| monolithic_no_composition | 0.1486 ± 0.0272 | 0.1966 ± 0.0151 | 2.8410 ± 0.1199 | 31.4130 ± 3.6350 | 0.0314 ± 0.0219 | 0.1651 ± 0.0225 |
| modular | 0.2631 ± 0.0378 | 0.4590 ± 0.0495 | 1.7918 ± 0.0676 | 14.7358 ± 0.1547 | 0.2249 ± 0.0280 | 0.2341 ± 0.0408 |
| modular_no_composition | 0.7604 ± 0.0863 | 0.7313 ± 0.0246 | 0.9467 ± 0.0304 | 6.3438 ± 0.4566 | 0.4009 ± 0.0463 | 0.3304 ± 0.0520 |
| monolithic_matched_examples | 0.5351 ± 0.1708 | 0.3143 ± 0.0553 | 1.3731 ± 0.3345 | 4.7753 ± 2.9009 | 0.0840 ± 0.0165 | 0.2302 ± 0.0490 |
| modular_matched_examples | 0.5784 ± 0.1007 | 0.5496 ± 0.0723 | 1.1022 ± 0.3323 | 6.1978 ± 4.1197 | 0.3582 ± 0.0284 | 0.1915 ± 0.0595 |

Per-operation in-domain held-out exact-match (mesh vs mandatory baselines):

| Op | Mesh | Monolithic | Monolithic (matched examples) | Modular | Modular (matched examples) |
|---|---|---|---|---|---|
| abs | 0.7200 ± 0.1095 | 0.1600 ± 0.1673 | 0.1200 ± 0.1095 | 0.4400 ± 0.2608 | 0.2000 ± 0.3464 |
| add | 0.9694 ± 0.0547 | 0.1225 ± 0.0593 | 0.4991 ± 0.1823 | 0.2523 ± 0.0533 | 0.6162 ± 0.1288 |
| div | 0.6857 ± 0.0117 | 0.1067 ± 0.0281 | 0.4324 ± 0.1091 | 0.3981 ± 0.1443 | 0.5829 ± 0.0281 |
| gt | 0.9766 ± 0.0164 | 0.1099 ± 0.0321 | 0.2450 ± 0.1093 | 0.9550 ± 0.0299 | 0.9550 ± 0.0191 |
| lt | 0.9982 ± 0.0040 | 0.1135 ± 0.0289 | 0.2306 ± 0.1325 | 0.9766 ± 0.0243 | 0.9784 ± 0.0137 |
| max | 0.9333 ± 0.0375 | 0.0667 ± 0.0187 | 0.5514 ± 0.1915 | 0.3027 ± 0.1112 | 0.8252 ± 0.1158 |
| min | 0.9676 ± 0.0137 | 0.1135 ± 0.0316 | 0.2288 ± 0.0670 | 0.5225 ± 0.1307 | 0.4973 ± 0.1486 |
| mul | 0.0631 ± 0.0263 | 0.0360 ± 0.0255 | 0.1441 ± 0.0981 | 0.0288 ± 0.0161 | 0.1009 ± 0.0424 |
| neg | 0.9200 ± 0.1095 | 0.1200 ± 0.1095 | 0.1200 ± 0.2683 | 0.4400 ± 0.1673 | 0.2000 ± 0.3464 |
| sub | 0.9766 ± 0.0207 | 0.0829 ± 0.0266 | 0.5712 ± 0.2207 | 0.2739 ± 0.0375 | 0.5405 ± 0.1779 |

Per-operation extrapolation exact-match:

| Op | Mesh | Monolithic | Modular |
|---|---|---|---|
| abs | 0.3516 ± 0.1939 | 0.0600 ± 0.0822 | 0.0000 ± 0.0000 |
| add | 0.6488 ± 0.1948 | 0.0280 ± 0.0032 | 0.1384 ± 0.0619 |
| div | 0.3024 ± 0.0446 | 0.0212 ± 0.0052 | 0.2584 ± 0.1316 |
| gt | 0.9060 ± 0.0499 | 0.0264 ± 0.0038 | 0.7172 ± 0.1147 |
| lt | 0.9792 ± 0.0122 | 0.0264 ± 0.0088 | 0.7356 ± 0.0403 |
| max | 0.4796 ± 0.0808 | 0.0168 ± 0.0054 | 0.0956 ± 0.0780 |
| min | 0.5284 ± 0.1537 | 0.0304 ± 0.0138 | 0.1856 ± 0.0828 |
| mul | 0.0060 ± 0.0093 | 0.0064 ± 0.0043 | 0.0080 ± 0.0063 |
| neg | 0.4924 ± 0.2189 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| sub | 0.5760 ± 0.1161 | 0.0212 ± 0.0077 | 0.1104 ± 0.0331 |

### 4.2 M1 — Model communication through deterministic graphs

| Arm | Add->Mul | Sub->Abs | Mul->Gt | Full diamond | Primitive latency (ms/sample) |
|---|---|---|---|---|---|
| mesh | 0.0500 ± 0.0158 | 0.5560 ± 0.1018 | 0.5820 ± 0.1843 | 0.0327 ± 0.0072 | 0.00268 ± 0.00020 |
| monolithic | 0.0260 ± 0.0096 | 0.1000 ± 0.0255 | 0.0390 ± 0.0175 | 0.0207 ± 0.0043 | 0.00352 ± 0.00013 |
| monolithic_no_composition | 0.0360 ± 0.0143 | 0.1240 ± 0.0288 | 0.0660 ± 0.0164 | 0.0087 ± 0.0090 | 0.00351 ± 0.00018 |
| modular | 0.0170 ± 0.0045 | 0.3900 ± 0.1373 | 0.3250 ± 0.0570 | 0.0200 ± 0.0033 | 0.01888 ± 0.00109 |
| modular_no_composition | 0.0470 ± 0.0208 | 0.4830 ± 0.1122 | 0.3660 ± 0.0528 | 0.0407 ± 0.0128 | 0.01889 ± 0.00125 |
| monolithic_matched_examples | 0.1640 ± 0.0515 | 0.0870 ± 0.0932 | 0.1110 ± 0.0432 | 0.1513 ± 0.0391 | 0.00344 ± 0.00009 |
| modular_matched_examples | 0.0780 ± 0.0220 | 0.1670 ± 0.2157 | 0.6160 ± 0.0541 | 0.1053 ± 0.0251 | 0.01901 ± 0.00183 |

Execution traces (intermediate outputs, ConceptMessage payloads, activated model ids, per-node latency) are stored under `execution_traces/`: `execution_traces/seed42_m1.json`, `execution_traces/seed43_m1.json`, `execution_traces/seed44_m1.json`, `execution_traces/seed45_m1.json`, `execution_traces/seed46_m1.json`. Trace payloads use the explicit `mesh.vector8.scalar.v1` schema and optional confidence remains unset (uncalibrated).

### 4.3 M2 — Compositional generalization

| Arm | Observed combos | Unseen combos | Unseen structures | Held-out composition mean | Composition extrapolation | Gen. gap (observed - unseen structure) |
|---|---|---|---|---|---|---|
| mesh | 0.4060 ± 0.0409 | 0.5540 ± 0.0280 | 0.2067 ± 0.0293 | 0.3889 ± 0.0205 | 0.0573 ± 0.0202 | 0.1993 ± 0.0301 |
| monolithic | 0.0520 ± 0.0102 | 0.0413 ± 0.0126 | 0.0333 ± 0.0118 | 0.0422 ± 0.0041 | 0.0060 ± 0.0028 | 0.0187 ± 0.0174 |
| monolithic_no_composition | 0.0440 ± 0.0080 | 0.0980 ± 0.0222 | 0.0500 ± 0.0153 | 0.0640 ± 0.0080 | 0.0040 ± 0.0037 | -0.0060 ± 0.0213 |
| modular | 0.2647 ± 0.0368 | 0.4187 ± 0.0345 | 0.1140 ± 0.0213 | 0.2658 ± 0.0183 | 0.0460 ± 0.0182 | 0.1507 ± 0.0390 |
| modular_no_composition | 0.2647 ± 0.0395 | 0.4893 ± 0.0292 | 0.1360 ± 0.0095 | 0.2967 ± 0.0204 | 0.0347 ± 0.0084 | 0.1287 ± 0.0363 |
| monolithic_matched_examples | 0.3860 ± 0.0421 | 0.1787 ± 0.0473 | 0.0720 ± 0.0183 | 0.2122 ± 0.0269 | 0.0227 ± 0.0092 | 0.3140 ± 0.0324 |
| modular_matched_examples | 0.3987 ± 0.0434 | 0.4833 ± 0.0232 | 0.2460 ± 0.0290 | 0.3760 ± 0.0205 | 0.0687 ± 0.0156 | 0.1527 ± 0.0465 |

Expression-depth curve (in-domain, mean exact-match across seeds):

| Arm | Depth 2 | Depth 3 | Depth 4 | Mean unique activated models | Mean activated model nodes |
|---|---|---|---|---|---|
| mesh | 0.3913 ± 0.0511 | 0.3387 ± 0.0370 | 0.1920 ± 0.0386 | 2.86 ± 0.00 | 2.89 ± 0.00 |
| monolithic | 0.0640 ± 0.0155 | 0.0447 ± 0.0141 | 0.0167 ± 0.0062 | 2.86 ± 0.00 | 2.89 ± 0.00 |
| monolithic_no_composition | 0.0733 ± 0.0131 | 0.0567 ± 0.0149 | 0.0393 ± 0.0142 | 2.86 ± 0.00 | 2.89 ± 0.00 |
| modular | 0.1413 ± 0.0378 | 0.1927 ± 0.0268 | 0.0667 ± 0.0194 | 2.86 ± 0.00 | 2.89 ± 0.00 |
| modular_no_composition | 0.3027 ± 0.0372 | 0.2447 ± 0.0233 | 0.1100 ± 0.0151 | 2.86 ± 0.00 | 2.89 ± 0.00 |
| monolithic_matched_examples | 0.1720 ± 0.0664 | 0.1580 ± 0.0198 | 0.0593 ± 0.0223 | 2.86 ± 0.00 | 2.89 ± 0.00 |
| modular_matched_examples | 0.1960 ± 0.0674 | 0.3393 ± 0.0320 | 0.2073 ± 0.0292 | 2.86 ± 0.00 | 2.89 ± 0.00 |

Observed combo count per suite and per-template activation counts are recorded in `metrics.json` (`suite_metrics[*].activated_model_range` / per-template info). All composition suites are unseen by MeshConcept during training by construction.

### 4.4 Continual learning — basic retention experiment

| Arm | Old before | Old after | Old retention | New acquisition | Combined suite | Frozen ckpts unchanged | Isolated unchanged | New-stage train s | Total params |
|---|---|---|---|---|---|---|---|---|---|
| mesh | 0.7298 ± 0.0249 | 0.7298 ± 0.0249 | 1.0000 ± 0.0000 | 0.9123 ± 0.0110 | 0.4360 ± 0.0320 | yes | yes | 12.38 ± 0.97 | 5,520 |
| monolithic_sequential | 0.2032 ± 0.0716 | 0.0670 ± 0.0313 | n/a | 0.3387 ± 0.0183 | 0.1773 ± 0.0390 | no | n/a | 2.64 ± 0.21 | 5,588 |
| monolithic_replay | 0.2032 ± 0.0716 | 0.3404 ± 0.0688 | n/a | 0.2480 ± 0.0297 | 0.1240 ± 0.0235 | no | n/a | 3.02 ± 0.22 | 5,588 |
| monolithic_sequential_matched_examples | 0.7311 ± 0.0374 | 0.0605 ± 0.0373 | 0.0794 ± 0.0499 | 0.8235 ± 0.0182 | 0.2000 ± 0.0160 | no | n/a | 13.08 ± 0.84 | 5,588 |
| monolithic_replay_matched_examples | 0.7311 ± 0.0374 | 0.7715 ± 0.0718 | 1.0664 ± 0.0601 | 0.7363 ± 0.0385 | 0.4580 ± 0.0433 | no | n/a | 14.94 ± 0.78 | 5,588 |

Mesh checkpoint hashes were verified before and after new-capability training: frozen checkpoints unchanged = yes; isolated frozen-model performance unchanged = yes; routing/interface compatibility = yes/yes. Combined suite accuracy after adding the new micro-models is reported above, so retention is not inferred from frozen weights alone.

### 4.5 Per-seed individual results

| Seed | Mesh add/sub | Mesh held-out comp | Monolithic comp | Modular comp | Mesh primitive extrap. | Mesh old retention | Mesh combined suite | Mesh new acquisition |
|---|---|---|---|---|---|---|---|---|
| 42 | 1.0000 | 0.3778 | 0.0433 | 0.2478 | 0.4958 | 1.0000 | 0.4300 | 0.9011 |
| 43 | 0.9279 | 0.3789 | 0.0389 | 0.2644 | 0.5304 | 1.0000 | 0.4633 | 0.9228 |
| 44 | 0.9640 | 0.3944 | 0.0400 | 0.2956 | 0.4934 | 1.0000 | 0.3833 | 0.9102 |
| 45 | 0.9955 | 0.3711 | 0.0400 | 0.2667 | 0.5336 | 1.0000 | 0.4567 | 0.9027 |
| 46 | 0.9775 | 0.4222 | 0.0489 | 0.2544 | 0.5820 | 1.0000 | 0.4467 | 0.9245 |

Per-seed values for every reported metric are in `metrics.json` (`arms[*].per_seed`, `retention[*].per_seed`) and in `results.csv`.

## 5. Statistical variability and pre-registered criteria

Five seeds are a small sample; sample standard deviations and paired per-seed differences are reported descriptively, not as high-powered significance tests.

| Criterion | Pre-registered threshold | Observed | Satisfied |
|---|---|---|---|
| add_sub_in_domain_exact_match | 0.9900 | 0.9730 ± 0.0290 | no |
| heldout_composition_exact_match | 0.9500 | 0.3889 ± 0.0205 | no |
| frozen_checkpoints_unchanged | true | yes | yes |
| isolated_frozen_models_no_degradation | max <= 0.0000 | {'42': 0.0, '43': 0.0, '44': 0.0, '45': 0.0, '46': 0.0} | yes |
| reproducible_across_seeds | all seeds + seed42 retrain hash | all_seeds=no, retrain=yes | no |

| Primary advantage metric | Pre-registered threshold | Observed | Satisfied |
|---|---|---|---|
| composition | improvement >= 0.0500, positive seeds >= 0.80 | mesh 0.3889 vs 0.3760 (modular_matched_examples); improvement 0.0129, positive seeds 0.80 | no |
| retention | improvement >= 0.0500, positive seeds >= 0.80 | mesh 1.0000 vs 0.0794 (monolithic_sequential_matched_examples); improvement 0.9206, positive seeds 1.00 | yes |
| active_parameters | active fraction <= 0.2500, total diff <= 0.1000 | active fraction 0.0988, total budget diff 0.0123 | yes |

At least one primary advantage satisfied: **yes**. All pre-registered criteria satisfied: **no**.

## 6. Observed failures

- Mesh add/sub in-domain exact-match mean 0.9730 is below the pre-registered threshold 0.9900.
- Mesh held-out composition exact-match mean 0.3889 is below the pre-registered threshold 0.9500.
- Mesh primitive `abs` in-domain exact-match 0.7200 < 0.99.
- Mesh primitive `add` in-domain exact-match 0.9694 < 0.99.
- Mesh primitive `div` in-domain exact-match 0.6857 < 0.99.
- Mesh primitive `gt` in-domain exact-match 0.9766 < 0.99.
- Mesh primitive `max` in-domain exact-match 0.9333 < 0.99.
- Mesh primitive `min` in-domain exact-match 0.9676 < 0.99.
- Mesh primitive `mul` in-domain exact-match 0.0631 < 0.99.
- Mesh primitive `neg` in-domain exact-match 0.9200 < 0.99.
- Mesh primitive `sub` in-domain exact-match 0.9766 < 0.99.
- Numerical extrapolation degraded primitive exact-match from 0.8210 to 0.5270.
- Mesh suite `comp_extrapolation` exact-match 0.0573 < 0.95.
- Mesh suite `comp_observed_combos` exact-match 0.4060 < 0.95.
- Mesh suite `comp_unseen_combos` exact-match 0.5540 < 0.95.
- Mesh suite `comp_unseen_structures` exact-match 0.2067 < 0.95.
- Mesh suite `depth_2` exact-match 0.3913 < 0.95.
- Mesh suite `depth_3` exact-match 0.3387 < 0.95.
- Mesh suite `depth_4` exact-match 0.1920 < 0.95.
- Reproducibility criterion (all seeds meet thresholds and seed-42 retrain hash match) was not satisfied.
- Baseline `monolithic_sequential_matched_examples` forgot old capabilities: mean retention 0.0794 (new acquisition 0.8235).

## 7. Limitations

- The tasks are tiny synthetic numerical operations with an 8-dimensional explicit vector interface; results do not establish natural-language, open-ended or large-scale intelligence.
- Capabilities are assigned manually by the experimenter; oracle routing is a deterministic control (no learned router, M3 deferred). MeshConcept receives no composition training, whereas dense baselines receive four-template composition fine-tuning, so training-data exposure differs and is documented rather than hidden.
- Matched per-model steps, matched active parameters and matched examples cannot all hold simultaneously across architectures; both the primary per-model-step condition and dense matched-examples arms are reported separately.
- Five seeds are a small sample; descriptive standard deviations are not a substitute for larger confirmatory studies.
- Retention is a single-step five-old/five-new test with frozen micro-models; full continual learning (M6), dynamic allocation (M4), learned routing (M3), NCM (M5) and large-scale sparse activation (M7) are deferred and not implemented.
- Raw inference latency is batched template execution latency; per-sample numbers are estimates. Peak memory is process/device-level, not per-arm.
- Dense baselines use conventional MLPs and a shared-trunk MoE; no transformer, evolutionary or RSI component is used, so results do not speak to those systems.

## 8. Reproduction instructions

```bash
# from repository root with the project virtual environment
python -m pytest tests/meshconcept -q
python -m pytest tests -q
# formal benchmark (protocol defaults: seeds 42-46, 1000 steps, CUDA)
seedcode mesh benchmark --device cuda --seeds 42 43 44 45 46 --steps 1000 --output outputs/meshconcept/v01
# CPU smoke test with the small smoke configuration
seedcode mesh benchmark --config configs/meshconcept/smoke.json --device cpu --output outputs/meshconcept/smoke
```

The protocol file (`protocol.json` in the output directory) is byte-for-byte derived from `configs/meshconcept/protocol_v1.json`; its SHA-256 and dataset/suite fingerprints are verified at benchmark start. Smoke runs are labelled `formal_protocol_run: false` and never emit promotion decisions.

## 9. Conclusions supported by evidence

- MeshConcept achieved mean add/sub in-domain exact-match 0.9730 and mean held-out composition exact-match 0.3889 across 5 seeds.
- Strongest non-mesh neural baseline on held-out composition: `modular_matched_examples` at 0.3760; mesh difference 0.0129.
- Strongest sequential monolithic retention baseline: `monolithic_sequential_matched_examples` at 0.0794; mesh retention 1.0000.
- Parameter accounting: mesh total 5,520 params, 552 active per call vs monolithic 5,588 total / 5,588 active per call (active fraction 0.0988).
- Frozen checkpoint integrity: yes; isolated frozen performance preserved: yes.

These conclusions are limited to the measured Phase 1 conditions. No claim is made that MeshConcept demonstrates emergent intelligence, learned reasoning, recursive self-improvement or any deferred milestone.

## 10. Recommendation

**Recommendation: `stop`**

- Primary accuracy criteria failed: add/sub in-domain exact-match threshold; held-out composition exact-match threshold. Record the failure, do not proceed to M3, and investigate.
- Do not automatically proceed to M3–M7. Preserve this evidence and obtain review before changing the protocol or architecture.
