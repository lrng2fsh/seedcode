# Model examination (v1)

This is a functional code-completion exam, not an IQ test. A model must generate
a Python function body and pass every hidden case for a task. The exam has four
skill families: integer arithmetic, conditionals, sequence aggregation and
counting algorithms. Each family has parameterized variants and edge cases.
The score is greedy pass@1, not training loss or text similarity. The generator
uses a fixed prompt protocol and a bounded token budget; unknown prompt
characters or excessive context length count as unsupported and cannot qualify.

## Run

Install the package with pip install -e ".[dev]". For automatic examination of
every training/evolution candidate, set these fields in your experiment YAML:

    evaluation:
      execution_enabled: true
      exam_seed: 1001
      exam_variants: 4
      exam_max_tokens: 128
      exam_threshold: 0.75
      exam_max_regression: 0.1
    fitness:
      functional_weight: 0.0

A ready-to-run configuration is provided:

    seedcode train --config configs/examination.yaml
    seedcode evolve --config configs/examination.yaml --generations 3 --output outputs/exam-evolution

This configuration uses a fixed ASCII tokenizer (no data leakage and stable
prompt character coverage). Existing train-only vocabularies may not support
all prompt characters. Do not change a tokenizer mid-lineage.

The examination is opt-in. To use development functional performance in
evolutionary selection, explicitly set functional_weight above zero. A failed
exam is not a hard reproduction gate: early models may all score zero and need
other learning signals. Qualification is a report status, not a release approval.

For a frozen, trusted checkpoint, without training again:

    seedcode examine --checkpoint outputs/smoke_test/checkpoints/final_model.pt --tokenizer outputs/smoke_test/tokenizer.json --seed 92017 --purpose audit --output outputs/audit/smoke_test/examination.json

Use the actual checkpoint and matching tokenizer. Checkpoints use PyTorch
pickle deserialization: never load untrusted checkpoints. Choose an audit seed
privately before evaluation; the example seed is public. Keep audit data,
reports and the generator out of training and evolutionary selection. Repeated
development exams are validation, not independent evidence of generalization.
Changing seeds varies cases and constants, not all underlying problem families.

    seedcode exam-report --path outputs
    seedcode exam-report --path outputs --html outputs/exam-dashboard.html
    seedcode dashboard --path outputs/exam-evolution/lineage.json

Reports contain suite fingerprint, protocol, pass@1, case pass rate, syntax
rate, prompt coverage, skill scores, qualification reasons, model parameters,
training tokens, steps and wall time (when available) and parent comparison if a comparable parent
report exists. The registry view scans examination.json files; use unique run
directories to retain history. Compare only matching suite, purpose and
protocol. Use --parent for standalone retention comparisons.

Qualification requires at least four tasks per family, full prompt coverage,
overall and each skill at or above the threshold, and no excessive regression
against a comparable supplied parent. Retention measures previously passed
tasks still passed, not all knowledge. A missing parent report does not prove
retention. Qualification thresholds are provisional engineering defaults.

## Execution boundary

Generated code is parsed into AST and interpreted by a bounded, allowlisted
interpreter. It is never passed to eval, exec, subprocess or Python bytecode
execution. Imports, attributes, arbitrary calls, recursion, while loops and
unbounded values are rejected. Supported operations include small integers,
lists, conditionals, bounded for loops and a few pure builtins. This is not
general Python and is not a substitute for a separately hardened OS sandbox
when adding arbitrary-code benchmarks. Unsupported valid Python may fail.

## Research limits

These exams establish only the measured narrow coding skills. The initial
suite is small and template-based; use separate held-out task families and
external benchmarks before claiming broad intelligence. Compare multiple
training seeds, fixed architectures, random search and inherited evolution
with matched training tokens/FLOPs and wall time. The registry records training tokens and other
cost metrics but does not run or enforce compute-matched baseline experiments.
No real model performance is implied by the oracle regression tests.

CI also trains and examines a sample model using the exam configuration and
publishes the JSON report and HTML dashboard as the `sample-model-examination`
workflow artifact. A low score is expected for some tiny models and is not a
CI failure; CI verifies the examination pipeline, not model intelligence.
