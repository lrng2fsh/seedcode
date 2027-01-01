# M4 Hypothesis Representation and Language

## 1. Executable JSON hypotheses

`seedcode/meshconcept/m4/hypotheses.py` defines `Hypothesis(spec, ...)` where `spec`
is a complete JSON-serializable structure and prediction is achieved by **executing**
that spec through `seedcode/meshconcept/m4/hypothesis_language.py`.  No opaque
closures/pickled functions are stored; memory and checkpoints persist only specs.

Every `Hypothesis` exposes:
- `kind` (`categorical` or `numeric`), `output`, `template`, `input_vars`;
- `expression()` human-readable rule;
- `predict_mapping(variables)`, `predict_batch(mapping_or_array)`;
- canonical spec fingerprint (SHA-256 of canonical JSON, excludes fit metadata) for
  identity/deduplication/memory;
- `permute_variables(mapping)` for variable relabeling/invariance tests;
- `to_dict/from_dict` with fit diagnostics kept in a non-semantic `metadata` field.

## 2. Categorical language

Unary primitive bank (deduplicated by 4-entry truth table):
`const(c)`, `add(k)`, `neg()`, `gate_inc(t)`, `gate_dec(t)`, `gate_set(t,v)`.

Templates:
1. `atomic`: `y = p(x_i)`.
   Spec: `{kind:"categorical", template:"atomic", output, input_vars:[i], primitive}`.
2. `conjunction_gated`: `y = p(x_i)` if `x_i>=t_i and x_j>=t_j` else `x_i`.
   Spec includes ordered `input_vars:[i,j]`, `gate_thresholds:{i:ti,j:tj}`, `primitive`,
   `fallback:"identity_on_first"`.
3. `switch`: `y = p_if(x_i)` if `x_j>=t` else `p_else(x_i)`.
   Spec includes `function_var`, `context_var`, `threshold`, `if_primitive`,
   `else_primitive`.

`hypothesis_generator.generate_categorical_candidates` enumerates all supported
in-language relations consistent with observed external rows.  Unobserved condition
branches are not enumerated until data support them; active coverage queries resolve
this boundary.  Behavioral duplicates over the full pairwise intervention pool are
deduplicated by `Investigator`.

## 3. Continuous language

Templates and parameters:
- `constant`: `a`;
- `linear`: `a + sum b_v x_v` (1–2 inputs);
- `quadratic`: `a + b x + c x^2` (one input);
- `threshold_relu`: `a + b x + c max(0, x-t)` (grid knot);
- `interaction`: `a + b x_i + c x_j + d x_i x_j`;
- `saturation`: `a + b tanh(x)`;
- `conditional_linear`: two linear branches split by `x_context >= t`;
- `physics_friction`: 1-D Coulomb friction with `m,f` parameters, enumerating both
  public variable role assignments for two-input continuous interfaces.

Generator fits each template by linear least squares / threshold grid search / coarse-
to-fine physics parameter search, ranks by BIC (`metadata.bic`), and retains competing
models for active discrimination.

## 4. Discovery inside language vs new representation

M4 makes **no claim of genuinely new representation creation**.  The declared
hypothesis language is the supplied inductive bias:
- categorical local primitives plus conjunction/switch composition;
- generic continuous equation templates plus one explicit friction physics template.

Outside-language episodes (e.g., ternary parity/mod-4, mixed trigonometric/rational
functions) cannot be expressed by this language.  After finite bounded search and
repeated validation rejection the investigator must report
`OUTSIDE_HYPOTHESIS_LANGUAGE` / `SEARCH_EXHAUSTED`, not force a wrong nearest rule.
Genuinely novel in-language hypotheses absent from current memory are diagnosed as
`GENUINE_UNEXPLAINED` / missing knowledge and can be stored in scientific memory.

## 5. Competing hypotheses and validation semantics

- Competing candidates are kept as an explicit version space of executable specs.
- Active experiments are selected only from predictions of surviving candidates.
- Candidate acceptance requires identical behavior across the full pairwise
  intervention query pool (categorical) / low-loss BIC-selected model with independent
  extrapolation validation (continuous) **and** an independent external validation on a
  fresh isolated environment instance (same public scenario structure, new sampling
  seed) over unseen interventions.
- Simulation outputs (`source="internal"`) are stored separately and never enter the
  external evidence store or validation acceptance.
