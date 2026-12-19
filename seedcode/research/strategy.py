"""Research programs are bounded scoring functions, not imported Python modules."""
from __future__ import annotations

import ast
import random
from seedcode.evaluation.restricted_python import parse_function, run_function
from seedcode.meta.policy import candidate_policy, digest

FEATURES = ("attempts", "successes", "mean_gain_milli", "novelty",
            "family", "episode_attempts", "episode_successes", "step", "episode_best_gain_milli")
INITIAL = "def score(features):\n    return -features[0]\n"
FAMILIES = ("functional", "selection", "mutation", "crossover", "retention", "shaping")


def compile_strategy(source):
    if not isinstance(source, str):
        raise ValueError("Expected source string")
    return parse_function(source, "score", ("features",))


def score(fn, features):
    if len(features) != len(FEATURES):
        raise ValueError("Invalid feature vector")
    result = run_function(fn, (list(features),))
    if type(result) is not int:
        raise ValueError("Strategy must return an integer")
    return result


def catalog(active, population):
    """A common, deterministic action space for every research strategy."""
    e, f = active["evolution"], active["fitness"]
    specs = [
        ("functional", "Reward executable solutions", {"fitness": {
            "functional_weight": .5 if f["functional_weight"] < .5 else .2}}),
        ("selection", "Test alternative selection pressure", {"evolution": {
            "selection_method": "roulette" if e["selection_method"] != "roulette" else "tournament"}}),
        ("mutation", "Explore a different mutation rate", {"evolution": {
            "mutation_rate": .65 if e["mutation_rate"] < .5 else .2}}),
        ("crossover", "Alter recombination bias", {"evolution": {
            "crossover_bias": .75 if e["crossover_bias"] < .6 else .25}}),
        ("retention", "Alter elite survival", {"evolution": {
            "elitism_count": 0 if e["elitism_count"] else 1}}),
        ("shaping", "Test nonlinear functional reward", {"fitness": {
            "functional_weight": max(.2, f["functional_weight"]),
            "score_powers": {**f["score_powers"], "functional":
                .5 if f["score_powers"].get("functional", 1.) >= 1 else 2.}}}),
    ]
    actions = []
    for family, hypothesis, changes in specs:
        proposal = {"kind": "policy", "hypothesis": hypothesis, "changes": changes}
        policy = candidate_policy(active, proposal, population)
        actions.append({"id": digest(policy), "family": family, "proposal": proposal,
                        "policy": policy})
    return actions


def features(action, memory, local, step):
    prior = [r for r in memory if r["family"] == action["family"]]
    gains = [r["gain"] if r["qualified"] else min(0., r["gain"]) for r in prior]
    avg = sum(gains)/len(gains) if gains else 0
    return [min(len(prior), 10000), min(sum(r["qualified"] for r in prior), 10000),
            int(max(-10000, min(10000, avg*1000))), int(not prior),
            FAMILIES.index(action["family"]), len(local),
            sum(r["qualified"] for r in local), step,
            int(max(0, min(10000, max([0.] + [r["gain"] for r in local if r["qualified"]])*1000)))]


def choose(source, actions, memory, local, rng, step):
    used = {r["action"] for r in local}
    available = [a for a in actions if a["id"] not in used]
    if not available:
        raise ValueError("Action catalog exhausted")
    if source is None:  # matched random-search baseline
        return rng.choice(available)
    fn = compile_strategy(source)
    # Seeded tie breaking; source never sees RNG state, audit data or host objects.
    ranked = [(score(fn, features(a, memory, local, step)), rng.random(), a)
              for a in available]
    return max(ranked, key=lambda row: (row[0], row[1]))[2]


def curiosity(memory, rng, previous_sources=(), parent_source=None):
    """Generate a new research algorithm from observed uncertainty and successes."""
    # Mutate a parent's integer constants without executing or importing its code.
    # Avoid mutating feature indices (subscripts); only direct arithmetic operands.
    if parent_source and rng.random() < .5:
        tree = ast.parse(parent_source)
        constants = [child for node in ast.walk(tree) if isinstance(node, ast.BinOp)
                     for child in (node.left, node.right)
                     if isinstance(child, ast.Constant) and type(child.value) is int
                     and 1 <= child.value <= 100]
        if constants:
            node = rng.choice(constants)
            old = node.value
            node.value = max(1, min(100, old + rng.choice([-3, -1, 1, 3])))
            source = ast.unparse(tree) + "\n"
            if node.value != old and source not in previous_sources:
                compile_strategy(source)
                return {"hypothesis": "Mutate an inherited research coefficient to test "
                        "whether the parent strategy can discover improvements more efficiently.",
                        "source": source}
    # The program is generated from a finite grammar; external source can also be supplied.
    counts = [sum(r["family"] == f for r in memory) for f in FAMILIES]
    successes = [sum(r["family"] == f and r["qualified"] for r in memory) for f in FAMILIES]
    focus = min(range(len(FAMILIES)), key=lambda i: (counts[i], rng.random()))
    exploit = max(range(len(FAMILIES)), key=lambda i: (successes[i], rng.random()))
    for _ in range(64):
        a, b, c, d = (rng.randint(1, 20) for _ in range(4))
        source = ("def score(features):\n"
                  f"    return {a} * features[1] + {b} * features[3] "
                  f"- {c} * features[0] + features[2] // {d} "
                  f"+ {b} * (features[4] == {focus}) + {a} * (features[4] == {exploit})\n")
        # bool arithmetic is not part of the interpreter's integer domain.
        source = source.replace(f"{b} * (features[4] == {focus})",
                                f"({b} if features[4] == {focus} else 0)")
        source = source.replace(f"{a} * (features[4] == {exploit})",
                                f"({a} if features[4] == {exploit} else 0)")
        if source not in previous_sources:
            compile_strategy(source)
            return {"hypothesis": f"Explore under-tested {FAMILIES[focus]} and exploit "
                    f"evidence for {FAMILIES[exploit]}; vary novelty and success weights.",
                    "source": source}
    raise ValueError("No fresh research program found")
