"""Minimal CLI for the persistent teacher-guided student workspace."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from seedcode.teaching.student import PersistentStudent


def _print(value):
    print(json.dumps(value, indent=2, sort_keys=True, default=str))


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m seedcode.teaching.cli")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("init")
    p.add_argument("workspace")
    p.add_argument("--seed", type=int, default=52)
    p.add_argument("--device", default="cpu")

    p = sub.add_parser("status")
    p.add_argument("workspace")
    p.add_argument("--device", default="cpu")

    p = sub.add_parser("lesson")
    p.add_argument("workspace")
    p.add_argument("--family", required=True)
    p.add_argument("--prompt", required=True)
    p.add_argument("--answer", required=True)
    p.add_argument("--note", default="")
    p.add_argument("--device", default="cpu")

    p = sub.add_parser("student-budget")
    p.add_argument("workspace")
    p.add_argument("--max-total-optimizer-updates", type=int, required=True)
    p.add_argument("--max-total-parameter-tokens", type=float, required=True)
    p.add_argument("--max-total-wall-seconds", type=float, required=True)
    p.add_argument("--max-total-input-tokens", type=int, required=True)
    p.add_argument("--max-disk-mb", type=float, required=True)
    p.add_argument("--max-process-memory-mb", type=float, required=True)
    p.add_argument("--device", default="cpu")

    p = sub.add_parser("train")
    p.add_argument("workspace")
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--max-parameter-tokens", type=float, required=True)
    p.add_argument("--max-wall-seconds", type=float, required=True)
    p.add_argument("--device", default="cpu")

    p = sub.add_parser("examine-dev")
    p.add_argument("workspace")
    p.add_argument("--device", default="cpu")

    p = sub.add_parser("diagnose")
    p.add_argument("workspace")
    p.add_argument("--limit", type=int, default=8)
    p.add_argument("--device", default="cpu")

    p = sub.add_parser("gradients")
    p.add_argument("workspace")
    p.add_argument("--device", default="cpu")

    p = sub.add_parser("budget")
    p.add_argument("workspace")
    p.add_argument("--max-wall-seconds", type=float, required=True)
    p.add_argument("--max-experiments", type=int, required=True)
    p.add_argument("--device", default="cpu")

    p = sub.add_parser("hypothesis")
    p.add_argument("workspace")
    p.add_argument("--text", required=True)
    p.add_argument("--expected-effect", default="")
    p.add_argument("--device", default="cpu")

    p = sub.add_parser("outcome")
    p.add_argument("workspace")
    p.add_argument("--hypothesis-id", required=True)
    p.add_argument("--outcome", required=True)
    p.add_argument("--device", default="cpu")

    p = sub.add_parser("branch")
    p.add_argument("workspace")
    p.add_argument("--name", required=True)
    p.add_argument("--device", default="cpu")

    p = sub.add_parser("restore")
    p.add_argument("workspace")
    p.add_argument("--version", required=True)
    p.add_argument("--branch", default=None)
    p.add_argument("--device", default="cpu")

    p = sub.add_parser("save")
    p.add_argument("workspace")
    p.add_argument("--label", default="manual")
    p.add_argument("--device", default="cpu")

    args = parser.parse_args(argv)
    if args.command == "init":
        _print(PersistentStudent.initialize(args.workspace, seed=args.seed,
                                            device=args.device).status())
        return
    student = PersistentStudent(args.workspace, device=args.device)
    if args.command == "status":
        _print(student.status())
    elif args.command == "lesson":
        _print(student.submit_lesson(family=args.family, prompt=args.prompt,
                                     answer=args.answer, teacher_note=args.note))
    elif args.command == "student-budget":
        _print(student.set_student_budget(
            max_total_optimizer_updates=args.max_total_optimizer_updates,
            max_total_parameter_tokens=args.max_total_parameter_tokens,
            max_total_wall_seconds=args.max_total_wall_seconds,
            max_total_input_tokens=args.max_total_input_tokens,
            max_disk_mb=args.max_disk_mb,
            max_process_memory_mb=args.max_process_memory_mb))
    elif args.command == "train":
        _print(student.train(max_steps=args.steps,
                             max_parameter_tokens=args.max_parameter_tokens,
                             max_wall_seconds=args.max_wall_seconds))
    elif args.command == "examine-dev":
        _print(student.evaluate_development())
    elif args.command == "diagnose":
        _print(student.diagnose_failures(args.limit))
    elif args.command == "gradients":
        _print(student.inspect_gradients())
    elif args.command == "budget":
        _print(student.set_teacher_budget(max_wall_seconds=args.max_wall_seconds,
                                          max_experiments=args.max_experiments))
    elif args.command == "hypothesis":
        _print(student.record_hypothesis(args.text,
                                         expected_effect=args.expected_effect))
    elif args.command == "outcome":
        _print(student.record_hypothesis_outcome(args.hypothesis_id,
                                                 outcome=args.outcome))
    elif args.command == "branch":
        _print(student.branch(args.name))
    elif args.command == "restore":
        _print(student.restore(args.version, branch=args.branch))
    elif args.command == "save":
        _print(student.save_checkpoint(args.label))


if __name__ == "__main__":
    main()
