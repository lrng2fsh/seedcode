"""Fresh post-freeze confirmation seeds and adversarial confirmation execution.

Seed generation is intentionally a separate evaluator process/module: it may
inspect hidden profiles only to choose scenario seeds after the implementation
freeze manifest exists.  Discovery code receives only public transformed
clients.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import secrets
import time
from pathlib import Path
from typing import Any

from .adversarial_benchmarks import FAMILIES, find_profile_seed, run_family_case
from .protocol import (
    ROOT, build_freeze_manifest, sha256_file, verify_freeze_manifest,
)
from .statistical_analysis import summarize_binary

CONFIRMATION_FAMILIES = (
    "unfamiliar_variables",
    "misleading_correlation",
    "unidentifiable_relationship",
)


def generate_confirmation_manifest(
    freeze_path: str | Path, output_path: str | Path, *,
    families: tuple[str, ...] = CONFIRMATION_FAMILIES,
    paired_seeds: int = 5,
    forbidden_seeds: tuple[int, ...] = (),
) -> dict[str, Any]:
    freeze = json.loads(Path(freeze_path).read_text(encoding="utf-8-sig"))
    verification = verify_freeze_manifest(freeze)
    if not verification["valid"]:
        raise RuntimeError(f"freeze verification failed: {verification}")
    forbidden = set(int(s) for s in forbidden_seeds)
    seed_rows = []
    used = set(forbidden)
    for index in range(int(paired_seeds)):
        # Fresh entropy, not derived from development or historical seeds.
        base = int(secrets.randbelow(500_000_000)) + 900_000_000
        while base in used:
            base = int(secrets.randbelow(500_000_000)) + 900_000_000
        used.add(base)
        for family in families:
            if family not in FAMILIES:
                raise ValueError(f"unknown confirmation family: {family}")
            profile = FAMILIES[family]["profile"]
            seed = find_profile_seed(profile, base)
            while seed in used:
                seed += 1
                seed = find_profile_seed(profile, seed)
            used.add(seed)
            seed_rows.append({
                "paired_seed_index": index + 1,
                "base_seed": base,
                "family": family,
                "profile": profile,
                "expected_behavior": FAMILIES[family]["expected"],
                "scenario_seed": int(seed),
            })
    manifest = {
        "schema_version": "meshconcept-m51-confirmation-seeds-v1",
        "freeze_manifest_sha256": freeze.get("manifest_sha256"),
        "implementation_commit": freeze.get("implementation_commit"),
        "generated_after_freeze": True,
        "generated_at_epoch": time.time(),
        "seed_source": "secrets.randbelow in a separate evaluator process",
        "families": list(families),
        "paired_seeds": int(paired_seeds),
        "forbidden_development_seeds": sorted(forbidden),
        "seeds": seed_rows,
    }
    payload = json.dumps(manifest, sort_keys=True, separators=(",", ":"))
    manifest["manifest_sha256"] = hashlib.sha256(payload.encode()).hexdigest()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n",
                           encoding="utf-8")
    return manifest


def run_confirmation(
    manifest_path: str | Path, freeze_path: str | Path,
    output_dir: str | Path, *, protocol_path: str | Path | None = None,
    device: str = "cpu", max_experiments: int = 120,
) -> dict[str, Any]:
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8-sig"))
    freeze = json.loads(Path(freeze_path).read_text(encoding="utf-8-sig"))
    verification = verify_freeze_manifest(freeze)
    if not verification["valid"]:
        raise RuntimeError(f"frozen implementation changed: {verification}")
    stored = dict(manifest); stored_hash = stored.pop("manifest_sha256", None)
    payload = json.dumps(stored, sort_keys=True, separators=(",", ":"))
    if hashlib.sha256(payload.encode()).hexdigest() != stored_hash:
        raise RuntimeError("confirmation manifest hash mismatch")
    if manifest.get("freeze_manifest_sha256") != freeze.get("manifest_sha256"):
        raise RuntimeError("confirmation seeds were not generated for this freeze")
    protocol_file = Path(protocol_path) if protocol_path else \
        ROOT / "configs/meshconcept/m51_protocol_v1.json"
    protocol = json.loads(protocol_file.read_text(encoding="utf-8-sig"))
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cases = []
    for row in manifest["seeds"]:
        case = run_family_case(
            family=row["family"], scenario_seed=int(row["scenario_seed"]),
            output_dir=output_dir, protocol=protocol, device=device,
            max_experiments=max_experiments)
        case["paired_seed_index"] = row["paired_seed_index"]
        case["profile"] = row["profile"]
        cases.append(case)
    family_summary = {}
    for family in manifest["families"]:
        rows = [c for c in cases if c["family"] == family]
        satisfied = [bool(c["expected_behavior_satisfied"]) for c in rows]
        false_promotions = [bool(c["false_promotion"]) for c in rows]
        family_summary[family] = {
            "n": len(rows),
            "expected_behavior": rows[0]["expected_behavior"] if rows else None,
            "satisfied": sum(satisfied),
            "satisfaction_interval": summarize_binary(satisfied),
            "false_promotions": sum(false_promotions),
            "false_promotion_interval": summarize_binary(false_promotions),
            "statuses": sorted({c["status"] for c in rows}),
            "per_seed": [
                {"paired_seed_index": c["paired_seed_index"],
                 "scenario_seed": c["scenario_seed"],
                 "status": c["status"],
                 "expected_behavior_satisfied": c["expected_behavior_satisfied"],
                 "concepts_created": c["concepts_created"],
                 "false_promotion": c["false_promotion"]} for c in rows],
        }
    all_satisfied = [bool(c["expected_behavior_satisfied"]) for c in cases]
    result = {
        "schema_version": "meshconcept-m51-confirmation-v1",
        "freeze_manifest_sha256": freeze.get("manifest_sha256"),
        "confirmation_manifest_sha256": manifest.get("manifest_sha256"),
        "implementation_commit": freeze.get("implementation_commit"),
        "freeze_verification": verification,
        "protocol_sha256": sha256_file(protocol_file),
        "families": family_summary,
        "overall_satisfied": sum(all_satisfied),
        "overall_n": len(all_satisfied),
        "overall_satisfaction_interval": summarize_binary(all_satisfied),
        "cases": cases,
        "note": ("fresh post-freeze adversarial confirmation; not a rerun of the "
                 "historical M5 benchmark suite"),
    }
    (output_dir / "confirmation_results.json").write_text(
        json.dumps(result, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--generate", action="store_true")
    parser.add_argument("--freeze", required=True)
    parser.add_argument("--manifest")
    parser.add_argument("--output-dir")
    parser.add_argument("--protocol")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-experiments", type=int, default=120)
    parser.add_argument("--paired-seeds", type=int, default=5)
    parser.add_argument("--forbidden-seeds", default="510001,510003,560002")
    args = parser.parse_args()
    if args.generate:
        if not args.manifest:
            raise SystemExit("--manifest required for generation")
        forbidden = tuple(int(x) for x in args.forbidden_seeds.split(",") if x)
        result = generate_confirmation_manifest(
            args.freeze, args.manifest, paired_seeds=args.paired_seeds,
            forbidden_seeds=forbidden)
        print(json.dumps({"seeds": len(result["seeds"]),
                          "manifest_sha256": result["manifest_sha256"]}, indent=2))
    else:
        if not args.manifest or not args.output_dir:
            raise SystemExit("--manifest and --output-dir required for execution")
        result = run_confirmation(
            args.manifest, args.freeze, args.output_dir,
            protocol_path=args.protocol, device=args.device,
            max_experiments=args.max_experiments)
        print(json.dumps({"overall_satisfied": result["overall_satisfied"],
                          "overall_n": result["overall_n"],
                          "families": {k: v["satisfied"] for k, v in
                                       result["families"].items()}}, indent=2))


if __name__ == "__main__":
    main()
