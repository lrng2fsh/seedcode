# Structured learning V2.5

Experimental branch, not merged. Prior GPU V2 evidence: 96/96 EOS stops, 0/96 solved independent tasks; best validation checkpoints selected; development examples show wrong numerical values, operation direction and variables. The diagnosis motivates the following matched neural experiment, not an assumption of general intelligence.

## Three arms

- **python:** same fixed tokenizer and autoregressive transformer, predicts complete Python function bodies.
- **ir-literal:** predicts a small expression language, e.g. `add(mul(a,80),b)`, `choose(ge(x,80),x,neg(x))`, or `sumwhere(xs,lt(item,80),1)`. The deterministic compiler translates only that predicted expression into Python. It does not see the instruction, expected answer, cases, or audit metadata. The reduction is generic: the network must predict the input, predicate, and contribution; it is not a count-below template selector.
- **ir-copy:** same IR, with optional `arg(i)` and `num(i)` leaves. A lexical resolver extracts the signature's ordered parameters and signed integer spans in instruction order only. The model predicts the slot index; incorrect, missing or out-of-range selections are not repaired. The resolved IR alone enters the compiler. These are explicit copy selectors, not a learned attention-pointer layer; this arm can also emit literals. Training includes both orders of mentioning two numbers. No rule chooses the operation or correct slot from the prompt.

The IR is bounded and allowlisted (expression depth/node/source limits, integer domain, fixed operations and arities, legal variable identifiers, one root filtered sum). It is not a general Python compiler or a fully statically typed language. Program effects and types are checked by the existing restricted interpreter. No generated code is executed through Python exec/eval. A separate Python compile-only diagnostic catches syntax that AST parsing alone does not; the original audit judge is unchanged. All arms use strict EOS termination, report raw output and decoder failures, and receive the same task prompts.

## Training and diagnostic design

2,214 original verified training prompts, 82 validation prompts: the existing V2 expanded corpus plus 120 training and 10 validation two-number prompts (disjoint pairs/wording). The IR converter consumes only reference programs, and compiled references are checked against original verified references on independent bounded inputs before training. The initial experiment used V2 Python lexical pieces. A follow-up introduces fixed atomic IR opcode tokens (the same vocabulary across **all three arms**, including direct Python), no grammar masking. This tests whether malformed opcode spelling is a bottleneck; use `--tokenizer python` to reproduce the initial tokenizer, or `--tokenizer opcode` (default) for the follow-up. Cross-tokenizer configurations have different vocabulary/parameter counts and a fresh suite, so they are not a matched causal comparison. Three arms within each configuration share the same ordered prompts and sample RNG per seed, model initialization, vocabulary, dimensions, batch, padded context, learning rate, and updates. Supervised target-token counts differ (different output representations), and fixed padded positions/parameter-token counts are compute proxies, not exact FLOPs. Cross-representation loss scales are not directly comparable.

The **34 development-only probes** distinguish recall (seen prompts with fresh values), unseen numerical literals, renamed parameters, novel paraphrases, novel operation combinations, and multiple numerical slots. Novel prompt groups are checked against train/validation; recall is explicitly in-sample wording. Composition contains familiar operations in unseen combinations; multi-slot uses new number pairs and both mention orders. These are targeted, narrow diagnostics, not a general programming benchmark. Probe results and the independent audit are never used for model fitting or checkpoint selection.

The public functional audit uses the existing task generator, restricted interpreter and qualification rules. A common fresh seed is drawn only after all checkpoints are frozen. Protocol labels include representation, EOS requirement, context and token limit. Across-arm outcomes use the same tasks, input budgets and evaluator but different output encodings. Do not present these results as proof of RSI or promote a research policy. Execution feedback here is scoring only: no reward training or iterative repair from audit results.

## Windows / GTX 1060

Keep your working virtual environment, CUDA-enabled PyTorch and NVIDIA driver. V2.5 uses the same transformer and explicit device selection. The development environment validates CPU; V2.5 physical GPU validation is a separate step.

```powershell
git fetch origin
git switch seedcode/structured-learning-v25
git pull
python -m pip install -e .
python -m pytest -q
seedcode structure --output outputs/v25-gpu --steps 1000 --seeds 42 43 44 --hidden 128 --layers 4 --heads 4 --context 192 --batch-size 16 --log-every 100 --max-tokens 128 --device cuda
```

Output: `structured.json`, manifest, tokenizer, initial/best/last weights, per-arm training curves, selected/initial audit reports, and factorized `diagnostics.json`. Each arm selects lowest validation loss only. Use a fresh output directory and fresh audit seed for new trials. `--audit-seed` replays an earlier suite; `--require-qualified` exits 2 after writing evidence if no arm passes the inherited multi-seed screen. A nonzero pass rate alone is not qualification; the gate also needs loss improvement, full coverage, at least 25% solved, two skill families, and at least two-thirds of a minimum three seeds.

## Limitations

The task families are public and bounded, not a hidden external coding benchmark. The IR expresses a narrow subset; generic reductions are only supported at the root. The copy resolver is a domain-independent lexical aid for this prompt format, not conceptual number understanding. Successful transfer to a new value does not establish novel-composition ability. Any qualified arm requires new untouched families, repeated independent experiments, and review before integrating into the original research engine. Main remains unchanged.

## Initial local results (2026-12-19)

Three paired seeds 42–44, CPU PyTorch 2.16.0+cpu, 400 updates, hidden 64, two layers/two heads, batch 8, context 160, max 128 generated tokens. The original Python-piece tokenizer configuration used 118,208 parameters per arm. Aggregate evidence: [initial configuration](evidence/structured-v25/python-pieces.json). All models failed qualification. Independent audit: direct Python 1/48 solved, literal IR 0/48, copy IR 0/48. The initial IR formats often misspelled operations, motivating optional atomic opcode tokens. Development probes (18 outcomes per factor except multi-slot 12):

| Arm | Recall | New number | New variable | Paraphrase | New composition | Multi-slot |
|---|---:|---:|---:|---:|---:|---:|
| Direct Python | 1/18 | 0/18 | 0/18 | 0/18 | 0/18 | 0/12 |
| Literal IR | 0/18 | 0/18 | 0/18 | 0/18 | 0/18 | 0/12 |
| Copy IR | 9/18 | 1/18 | 2/18 | 6/18 | 0/18 | 0/12 |

[Successful initial copy development generations](evidence/structured-v25/initial-copy-development-successes.json) include increasing x by unseen 131 and counting values in a renamed parameter. These are targeted development transfer, not an independent audit win or compositional generalization. The initial report's implementation hashes precede the optional opcode tokenizer and per-row decode-status reporting addition. It remains reproducible in method with `--tokenizer python`, the same settings and its recorded audit seed; the protocol label now identifies the tokenizer.

## Atomic opcode follow-up

Same three paired seeds and training settings, with shared atomic opcode tokens and 119,232 parameters per arm. A new audit seed was frozen before training. [Raw report](evidence/structured-v25/opcode-pieces.json).

| Arm | Independent audit solved | Audit IR compiled | Recall | New number | New variable | Paraphrase | New composition | Multi-slot |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Direct Python | 0/48 | N/A | 0/18 | 0/18 | 0/18 | 0/18 | 0/18 | 0/12 |
| Literal IR | 0/48 | 27/48 | 0/18 | 0/18 | 0/18 | 0/18 | 0/18 | 0/12 |
| Copy IR | 2/48 | 12/48 | 12/18 | 4/18 | 4/18 | 4/18 | 0/18 | 0/12 |

Copy IR independently solved one task on seed 42, one on seed 43, and none on seed 44. No arm qualified; no candidate or research policy was promoted. Compilation alone is not functional correctness. The two tokenizer experiments use different audit seeds and slightly different vocabulary/model sizes, so their results cannot isolate a causal opcode effect. The copy arm's narrow advantage within the matched follow-up is exploratory, not statistically established. New composition and multi-slot probes remain unsolved. Local regression suite: 148 passed. CUDA execution of V2.5 remains to be verified on the target GPU.
