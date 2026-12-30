"""Persistent teacher-guided neural student workspace (T1.1).

Reuses existing TinyCodeModel, AdamW optimizer-state utilities, atomic
persistence, deterministic solvers and M4.3 task/evaluation components.
Audit/final evaluation is intentionally outside this teacher-facing API and
is delegated to a separate evaluator process.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import shutil
import time
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch

from seedcode.core.config import ModelConfig
from seedcode.datasets.tokenizer import CharTokenizer
from seedcode.experiments.adaptive_graph.m41.runner import greedy_answer
from seedcode.experiments.adaptive_graph.m41.tasks import (
    _arithmetic_candidate, _rule_composition_candidate,
)
from seedcode.experiments.adaptive_graph.m42.solvers import (
    solve_arithmetic, solve_rule_composition, solve_rule_discovery,
)
from seedcode.experiments.adaptive_graph.m43.benchmark import (
    M43Task, generate_tasks, solve_pattern, solve_sequence,
)
from seedcode.experiments.adaptive_graph.m43.representations import (
    FIXED_ALPHABET, encode_text_pair,
)
from seedcode.models.transformer import TinyCodeModel
from seedcode.neural_graph.budgets import process_rss_mb, training_flops_proxy
from seedcode.neural_graph.optimizer_state import create_adamw_optimizer
from seedcode.neural_graph.persistence import (
    _atomic_write, _atomic_write_json, compute_manifest_sha256,
)
from seedcode.teaching.integrity import normalize_prompt, prompt_digest
from seedcode.training.trainer import set_seed

TEACHER_SCHEMA_VERSION = "teacher-guided-student-v1.1"
MODEL_SPEC = {"hidden_size": 64, "num_layers": 2, "num_heads": 4}
CONTEXT_LENGTH = 192
MASTERY_THRESHOLD = 0.80
SUPPORTED_FAMILIES = (
    "pattern_recognition", "sequence_prediction", "arithmetic",
    "rule_discovery", "rule_composition",
)
_FAMILY_ALIASES = {
    "pattern": "pattern_recognition",
    "pattern_recognition": "pattern_recognition",
    "sequence": "sequence_prediction",
    "sequence_prediction": "sequence_prediction",
    "arithmetic": "arithmetic",
    "rule_discovery": "rule_discovery",
    "rule_composition": "rule_composition",
}


class StudentError(ValueError):
    """Invalid teacher/student operation."""


class BudgetError(StudentError):
    """Explicit budget is missing, invalid or exceeded."""


class AuditAccessError(PermissionError):
    """Independent audit/final evaluation is inaccessible to the teacher."""


def _now() -> float:
    return time.time()


def _tokenizer_digest(tokenizer: CharTokenizer) -> str:
    payload = {"char2idx": tokenizer.char2idx, "unk_id": tokenizer.unk_id}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def canonical_family(family: str) -> str:
    canonical = _FAMILY_ALIASES.get(family)
    if canonical is None:
        raise StudentError(f"Unsupported lesson family: {family}")
    return canonical


def verify_lesson(family: str, prompt: str, answer: str) -> dict[str, Any]:
    """Independently verify supported lesson answers; arbitrary strings are never trusted."""
    canonical = canonical_family(family)
    task = SimpleNamespace(prompt=prompt, answer=answer)
    solvers = {
        "pattern_recognition": solve_pattern,
        "sequence_prediction": solve_sequence,
        "arithmetic": solve_arithmetic,
        "rule_discovery": solve_rule_discovery,
        "rule_composition": solve_rule_composition,
    }
    try:
        predicted = str(solvers[canonical](task))
    except Exception as exc:
        raise StudentError(f"Independent verification failed for {family}: {exc}") from exc
    if predicted != str(answer):
        raise StudentError(
            f"Lesson answer rejected: solver expected {predicted!r}, got {answer!r}")
    return {
        "method": f"deterministic_solver:{canonical}",
        "independent": True,
        "predicted": predicted,
        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        "verified_at": _now(),
    }


def _capture_rng() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }
    try:
        import numpy as np
        state["numpy"] = np.random.get_state()
    except Exception:
        state["numpy"] = None
    return state


def _restore_rng(state: dict[str, Any]) -> None:
    random.setstate(state["python"])
    torch.set_rng_state(state["torch"])
    if torch.cuda.is_available() and state.get("cuda"):
        torch.cuda.set_rng_state_all(state["cuda"])
    if state.get("numpy") is not None:
        try:
            import numpy as np
            np.random.set_state(state["numpy"])
        except Exception:
            pass


class PersistentStudent:
    """A checkpointed, branchable fixed-architecture student."""

    def __init__(self, workspace: str | Path, *, device: str = "cpu"):
        self.workspace = Path(workspace)
        self.state_path = self.workspace / "workspace.json"
        if not self.state_path.exists():
            raise StudentError(f"Student workspace not initialized: {self.workspace}")
        self.state = json.loads(self.state_path.read_text(encoding="utf-8"))
        if self.state.get("schema_version") != TEACHER_SCHEMA_VERSION:
            raise StudentError("Unsupported student workspace schema")
        self.device = torch.device(device)
        self.tokenizer = CharTokenizer.load(self.workspace / "tokenizer.json")
        if _tokenizer_digest(self.tokenizer) != self.state["tokenizer_sha256"]:
            raise StudentError("Tokenizer identity mismatch")
        self._lock_depth = 0
        self.model: TinyCodeModel | None = None
        self.optimizer: torch.optim.AdamW | None = None
        self._loaded_version: str | None = None
        self._load_branch_head(self.state["active_branch"])

    # ------------------------------------------------------------------
    # Locking and workspace creation
    # ------------------------------------------------------------------
    @contextmanager
    def _locked(self):
        if getattr(self, "_lock_depth", 0) > 0:
            self._lock_depth += 1
            try:
                yield
            finally:
                self._lock_depth -= 1
            return
        lock_path = self.workspace / ".workspace.lock"
        fd = None
        try:
            fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, str(os.getpid()).encode())
            os.close(fd)
            fd = None
        except FileExistsError as exc:
            raise StudentError("Workspace is locked by another writer") from exc
        self._lock_depth = 1
        try:
            yield
        finally:
            self._lock_depth = 0
            try:
                lock_path.unlink()
            except FileNotFoundError:
                pass

    @classmethod
    def initialize(cls, workspace: str | Path, *, seed: int = 52,
                   device: str = "cpu") -> "PersistentStudent":
        workspace = Path(workspace)
        if workspace.exists() and any(workspace.iterdir()):
            raise StudentError(f"Workspace must be fresh: {workspace}")
        workspace.mkdir(parents=True, exist_ok=True)
        tokenizer = CharTokenizer.from_text(
            FIXED_ALPHABET + "\nTASK ALPHABET: 0123456789abcdefghijklmnopqrstuvwxyz"
            "ABCDEFGHIJKLMNOPQRSTUVWXYZ +-*/()=,:;<>|?[]{}'_\"`\n")
        tokenizer.save(workspace / "tokenizer.json")
        state = {
            "schema_version": TEACHER_SCHEMA_VERSION,
            "created_at": _now(),
            "seed": seed,
            "tokenizer_sha256": _tokenizer_digest(tokenizer),
            "active_branch": "main",
            "branches": {"main": {"head": None, "parent": None, "created_at": _now()}},
            "next_version": 1,
            "capabilities": {
                "graph_growth": False,
                "graph_pruning": False,
                "selective_freezing": False,
                "audit_final_access": False,
            },
            "student_budget": None,
            "cumulative": {
                "optimizer_updates": 0, "input_tokens": 0,
                "parameter_tokens": 0.0, "estimated_flops": 0.0,
                "wall_seconds": 0.0, "peak_device_memory_mb": 0.0,
                "peak_process_memory_mb": 0.0,
            },
            "teacher_budget": None,
            "teacher_experiments_total": 0,
            "teacher_budget_history": [],
            "development_diagnostic_counter": 0,
            "reserved_evaluation_prompts": [],
            "evaluation_history": [],
            "history": [],
        }
        (workspace / "hypotheses.jsonl").write_text("", encoding="utf-8")
        (workspace / "mastery.json").write_text(json.dumps({
            "schema_version": "student-mastery-profile-v1.1",
            "threshold": MASTERY_THRESHOLD,
            "training_memorization": {},
            "development_performance": {},
            "independent_mastery": {},
            "unverified_claims": [],
            "evidence": [],
        }, indent=2) + "\n", encoding="utf-8")
        _atomic_write_json(workspace / "workspace.json", state)
        student = cls.__new__(cls)
        student.workspace = workspace
        student.state_path = workspace / "workspace.json"
        student.state = state
        student.device = torch.device(device)
        student.tokenizer = tokenizer
        student._lock_depth = 1
        student.model = student._new_model()
        student.optimizer = create_adamw_optimizer(
            student.model, lr=0.001, weight_decay=0.01)
        student._loaded_version = None
        student._optimizer_config = {"lr": 0.001, "weight_decay": 0.01}
        lock_path = workspace / ".workspace.lock"
        fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, str(os.getpid()).encode())
        os.close(fd)
        try:
            student._save_checkpoint(label="initial", lesson_ids=[])
        finally:
            student._lock_depth = 0
            try:
                lock_path.unlink()
            except FileNotFoundError:
                pass
        return student

    def _model_config(self) -> ModelConfig:
        return ModelConfig(
            vocab_size=self.tokenizer.vocab_size,
            context_length=CONTEXT_LENGTH,
            hidden_size=MODEL_SPEC["hidden_size"],
            num_layers=MODEL_SPEC["num_layers"],
            num_heads=MODEL_SPEC["num_heads"],
            dropout=0.0,
            activation="gelu",
        )

    def _new_model(self) -> TinyCodeModel:
        set_seed(int(self.state["seed"]))
        return TinyCodeModel(self._model_config()).to(self.device)

    def _checkpoint_dir(self, version_id: str) -> Path:
        return self.workspace / "checkpoints" / version_id

    # ------------------------------------------------------------------
    # Verified checkpoint loading and transactional publication
    # ------------------------------------------------------------------
    def _verify_checkpoint(self, version_id: str, seen: set[str] | None = None) -> dict[str, Any]:
        seen = seen or set()
        if version_id in seen:
            raise StudentError(f"Checkpoint lineage cycle at {version_id}")
        seen.add(version_id)
        path = self._checkpoint_dir(version_id)
        lineage_path = path / "lineage.json"
        if not lineage_path.exists():
            raise StudentError(f"Missing checkpoint lineage: {version_id}")
        lineage = json.loads(lineage_path.read_text(encoding="utf-8"))
        if lineage.get("schema_version") != "student-checkpoint-v1":
            raise StudentError("Unsupported checkpoint lineage schema")
        if lineage.get("version_id") != version_id:
            raise StudentError("Checkpoint version mismatch")
        if lineage.get("tokenizer_sha256") != self.state["tokenizer_sha256"]:
            raise StudentError("Checkpoint tokenizer identity mismatch")
        recorded = lineage.get("manifest_sha256")
        expected = compute_manifest_sha256({
            key: value for key, value in lineage.items() if key != "manifest_sha256"})
        if recorded != expected:
            raise StudentError("Checkpoint lineage manifest mismatch")
        for filename in ("model.pt", "optimizer.pt", "rng.pt"):
            file_path = path / filename
            if not file_path.exists():
                raise StudentError(f"Missing checkpoint file: {version_id}/{filename}")
            digest = hashlib.sha256(file_path.read_bytes()).hexdigest()
            if lineage.get("files", {}).get(filename) != digest:
                raise StudentError(f"Checkpoint file hash mismatch: {version_id}/{filename}")
        payload = torch.load(path / "model.pt", map_location="cpu", weights_only=False)
        if payload.get("version_id") != version_id:
            raise StudentError("Model payload version mismatch")
        if payload.get("parent_version") != lineage.get("parent_version"):
            raise StudentError("Checkpoint parent lineage mismatch")
        if payload.get("tokenizer_sha256") != self.state["tokenizer_sha256"]:
            raise StudentError("Model payload tokenizer mismatch")
        parent = lineage.get("parent_version")
        if parent is not None:
            self._verify_checkpoint(parent, seen)
        return lineage

    def verify_checkpoint(self, version_id: str) -> dict[str, Any]:
        with self._locked():
            return self._verify_checkpoint(version_id)

    def _load_branch_head(self, branch: str) -> None:
        if branch not in self.state["branches"]:
            raise StudentError(f"Unknown branch: {branch}")
        head = self.state["branches"][branch]["head"]
        if head is None:
            raise StudentError("Branch has no checkpoint")
        self._load_checkpoint(head)

    def _load_checkpoint(self, version_id: str) -> None:
        self._verify_checkpoint(version_id)
        path = self._checkpoint_dir(version_id)
        payload = torch.load(path / "model.pt", map_location="cpu", weights_only=False)
        model = TinyCodeModel(ModelConfig(**payload["config"]))
        model.load_state_dict(payload["state_dict"], strict=True)
        model.head.weight = model.tok_emb.weight
        model.to(self.device)
        optimizer = create_adamw_optimizer(
            model, lr=payload["optimizer_config"]["lr"],
            weight_decay=payload["optimizer_config"]["weight_decay"])
        optimizer.load_state_dict(torch.load(path / "optimizer.pt", map_location="cpu",
                                             weights_only=False))
        for group in optimizer.param_groups:
            group["lr"] = payload["optimizer_config"]["lr"]
        _restore_rng(torch.load(path / "rng.pt", map_location="cpu", weights_only=False))
        self.model = model
        self.optimizer = optimizer
        self._loaded_version = version_id
        self._optimizer_config = payload["optimizer_config"]

    def _save_checkpoint(self, *, label: str, lesson_ids: list[str],
                         extra: dict[str, Any] | None = None) -> dict[str, Any]:
        if self.model is None or self.optimizer is None:
            raise StudentError("Student model is not loaded")
        version_id = f"v{int(self.state['next_version']):06d}"
        self.state["next_version"] = int(self.state["next_version"]) + 1
        branch = self.state["active_branch"]
        parent = self.state["branches"][branch].get("head")
        final_path = self._checkpoint_dir(version_id)
        if final_path.exists():
            raise StudentError(f"Checkpoint already exists: {version_id}")
        staging = self.workspace / "checkpoints" / f".staging-{version_id}-{os.getpid()}"
        if staging.exists():
            shutil.rmtree(staging)
        staging.mkdir(parents=True, exist_ok=True)
        try:
            opt_config = {
                "lr": float(self.optimizer.param_groups[0]["lr"]),
                "weight_decay": float(self.optimizer.param_groups[0]["weight_decay"]),
            }
            model_payload = {
                "config": asdict(self.model.config),
                "state_dict": self.model.state_dict(),
                "tokenizer_sha256": self.state["tokenizer_sha256"],
                "version_id": version_id,
                "parent_version": parent,
                "label": label,
                "optimizer_config": opt_config,
            }
            _atomic_write(staging / "model.pt", lambda tmp: torch.save(model_payload, tmp))
            _atomic_write(staging / "optimizer.pt",
                          lambda tmp: torch.save(self.optimizer.state_dict(), tmp))
            _atomic_write(staging / "rng.pt", lambda tmp: torch.save(_capture_rng(), tmp))
            lineage = {
                "schema_version": "student-checkpoint-v1",
                "version_id": version_id,
                "parent_version": parent,
                "branch": branch,
                "label": label,
                "lesson_ids": list(lesson_ids),
                "tokenizer_sha256": self.state["tokenizer_sha256"],
                "created_at": _now(),
                "extra": extra or {},
                "files": {
                    name: hashlib.sha256((staging / name).read_bytes()).hexdigest()
                    for name in ("model.pt", "optimizer.pt", "rng.pt")
                },
            }
            lineage["manifest_sha256"] = compute_manifest_sha256(lineage)
            _atomic_write_json(staging / "lineage.json", lineage)
            os.replace(staging, final_path)
            self.state["branches"][branch]["head"] = version_id
            self._loaded_version = version_id
            _atomic_write_json(self.state_path, self.state)
            self._verify_checkpoint(version_id)
            return lineage
        except Exception:
            if staging.exists():
                shutil.rmtree(staging, ignore_errors=True)
            raise

    def save_checkpoint(self, label: str = "manual") -> dict[str, Any]:
        with self._locked():
            return self._save_checkpoint(label=label, lesson_ids=[])

    # ------------------------------------------------------------------
    # Inspection, capabilities, branches
    # ------------------------------------------------------------------
    def status(self) -> dict[str, Any]:
        active = self.state["active_branch"]
        return {
            "workspace": str(self.workspace),
            "schema_version": self.state["schema_version"],
            "seed": self.state["seed"],
            "tokenizer_sha256": self.state["tokenizer_sha256"],
            "active_branch": active,
            "head": self.state["branches"][active]["head"],
            "branches": self.state["branches"],
            "model_parameters": self.model.param_count(),
            "capabilities": self.state["capabilities"],
            "cumulative": self.state.get("cumulative"),
            "student_budget": self.state.get("student_budget"),
            "teacher_budget": self.state.get("teacher_budget"),
            "teacher_experiments_total": self.state.get("teacher_experiments_total", 0),
            "lesson_count": len(self._lessons()),
            "history_sessions": len(self.state["history"]),
            "mastery": self.mastery_profile(),
        }

    def set_student_budget(self, *, max_total_optimizer_updates: int,
                           max_total_parameter_tokens: float,
                           max_total_wall_seconds: float,
                           max_total_input_tokens: int,
                           max_disk_mb: float,
                           max_process_memory_mb: float) -> dict[str, Any]:
        with self._locked():
            values = (max_total_optimizer_updates, max_total_parameter_tokens,
                      max_total_wall_seconds, max_total_input_tokens,
                      max_disk_mb, max_process_memory_mb)
            if any(value <= 0 for value in values):
                raise BudgetError("All cumulative student budget values must be positive")
            if self.state.get("student_budget") is not None:
                raise StudentError("Cumulative student budget is immutable once configured")
            self.state["student_budget"] = {
                "max_total_optimizer_updates": int(max_total_optimizer_updates),
                "max_total_parameter_tokens": float(max_total_parameter_tokens),
                "max_total_wall_seconds": float(max_total_wall_seconds),
                "max_total_input_tokens": int(max_total_input_tokens),
                "max_disk_mb": float(max_disk_mb),
                "max_process_memory_mb": float(max_process_memory_mb),
                "created_at": _now(),
            }
            _atomic_write_json(self.state_path, self.state)
            return self.state["student_budget"]

    def set_teacher_budget(self, *, max_wall_seconds: float,
                           max_experiments: int) -> dict[str, Any]:
        with self._locked():
            if max_wall_seconds <= 0 or max_experiments <= 0:
                raise BudgetError("Teacher budget must be positive")
            if self.state.get("teacher_budget") is not None:
                raise StudentError(
                    "Teacher budget already configured; resets cannot bypass experiment limits")
            self.state["teacher_budget"] = {
                "max_wall_seconds": float(max_wall_seconds),
                "max_experiments": int(max_experiments),
                "started_at": _now(),
            }
            self.state.setdefault("teacher_budget_history", []).append(
                {"event": "configured", "at": _now()})
            _atomic_write_json(self.state_path, self.state)
            return self.state["teacher_budget"]

    def branch(self, name: str, *, from_branch: str | None = None) -> dict[str, Any]:
        with self._locked():
            if name in self.state["branches"]:
                raise StudentError(f"Branch already exists: {name}")
            source = from_branch or self.state["active_branch"]
            if source not in self.state["branches"]:
                raise StudentError(f"Unknown source branch: {source}")
            self.state["branches"][name] = {
                "head": self.state["branches"][source]["head"],
                "parent": source, "created_at": _now(),
            }
            self.state["active_branch"] = name
            _atomic_write_json(self.state_path, self.state)
            self._load_branch_head(name)
            return self.state["branches"][name]

    def activate_branch(self, name: str) -> dict[str, Any]:
        with self._locked():
            if name not in self.state["branches"]:
                raise StudentError(f"Unknown branch: {name}")
            self.state["active_branch"] = name
            _atomic_write_json(self.state_path, self.state)
            self._load_branch_head(name)
            return {"active_branch": name, "head": self.state["branches"][name]["head"]}

    def restore(self, version_id: str, *, branch: str | None = None) -> dict[str, Any]:
        with self._locked():
            self._verify_checkpoint(version_id)
            target = branch or self.state["active_branch"]
            if target not in self.state["branches"]:
                self.state["branches"][target] = {
                    "head": None, "parent": None, "created_at": _now()}
            self.state["branches"][target]["head"] = version_id
            self.state["active_branch"] = target
            _atomic_write_json(self.state_path, self.state)
            self._load_checkpoint(version_id)
            return {"branch": target, "head": version_id, "restored": True}

    def lineage(self, version_id: str | None = None) -> dict[str, Any]:
        version_id = version_id or self._loaded_version
        path = self._checkpoint_dir(str(version_id)) / "lineage.json"
        if not path.exists():
            raise StudentError(f"Unknown checkpoint: {version_id}")
        return json.loads(path.read_text(encoding="utf-8"))

    # ------------------------------------------------------------------
    # Lessons, hypotheses and separated mastery evidence
    # ------------------------------------------------------------------
    def _lessons_path(self, lesson_id: str) -> Path:
        return self.workspace / "lessons" / f"{lesson_id}.json"

    def _lessons(self) -> list[dict[str, Any]]:
        folder = self.workspace / "lessons"
        if not folder.exists():
            return []
        return [json.loads(p.read_text(encoding="utf-8"))
                for p in sorted(folder.glob("*.json"))]

    def _prompt_hash(self, prompt: str) -> str:
        return prompt_digest(prompt, normalized=False)

    def _normalized_prompt_hash(self, prompt: str) -> str:
        return prompt_digest(prompt, normalized=True)

    def _reserved_prompt_digests(self) -> set[str]:
        return set(self.state.get("reserved_evaluation_prompts", []))

    def submit_lesson(self, *, family: str, prompt: str, answer: str,
                      teacher_note: str = "",
                      teacher_metadata: dict[str, Any] | None = None,
                      lesson_id: str | None = None) -> dict[str, Any]:
        with self._locked():
            canonical = canonical_family(family)
            if not prompt or answer is None or str(answer) == "":
                raise StudentError("Lesson family, prompt and answer are required")
            if self.tokenizer.unk_id in self.tokenizer.encode(prompt + str(answer)):
                raise StudentError("Lesson contains characters outside tokenizer identity")
            reserved = self._reserved_prompt_digests()
            if (self._prompt_hash(prompt) in reserved
                    or self._normalized_prompt_hash(prompt) in reserved):
                raise StudentError("Evaluation prompts cannot be submitted as training lessons")
            verification = verify_lesson(canonical, prompt, str(answer))
            lesson_id = lesson_id or hashlib.sha256(
                f"{canonical}|{prompt}|{answer}".encode()).hexdigest()[:16]
            if self._lessons_path(lesson_id).exists():
                raise StudentError(f"Lesson already exists: {lesson_id}")
            record = {
                "schema_version": "student-lesson-v1.1",
                "lesson_id": lesson_id,
                "family": canonical,
                "prompt": prompt,
                "answer": str(answer),
                "status": "independently_verified",
                "verification": verification,
                "teacher_note": teacher_note,
                "teacher_metadata": teacher_metadata or {},
                "created_at": _now(),
            }
            _atomic_write_json(self._lessons_path(lesson_id), record)
            return record

    def _record_hypothesis_event(self, event: dict[str, Any]) -> None:
        path = self.workspace / "hypotheses.jsonl"
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, sort_keys=True) + "\n")

    def record_hypothesis(self, hypothesis: str, *, expected_effect: str = "",
                          metadata: dict[str, Any] | None = None) -> dict[str, Any]:
        with self._locked():
            budget = self.state.get("teacher_budget")
            if not budget:
                raise BudgetError("Set an explicit teacher budget before experiments")
            count = int(self.state.get("teacher_experiments_total", 0))
            if count >= int(budget["max_experiments"]):
                raise BudgetError("Teacher experiment count budget exhausted")
            if _now() - float(budget["started_at"]) > float(budget["max_wall_seconds"]):
                raise BudgetError("Teacher wall budget exhausted")
            self.state["teacher_experiments_total"] = count + 1
            _atomic_write_json(self.state_path, self.state)
            event = {
                "event": "hypothesis",
                "hypothesis_id": hashlib.sha256(
                    f"{count}|{hypothesis}|{_now()}".encode()).hexdigest()[:16],
                "hypothesis": hypothesis,
                "expected_effect": expected_effect,
                "metadata": metadata or {},
                "status": "unverified",
                "created_at": _now(),
            }
            self._record_hypothesis_event(event)
            profile = self.mastery_profile()
            profile["unverified_claims"].append({
                "hypothesis_id": event["hypothesis_id"], "claim": hypothesis,
                "status": "unverified", "created_at": event["created_at"]})
            self._write_mastery(profile)
            return event

    def record_hypothesis_outcome(self, hypothesis_id: str, *, outcome: str,
                                  evidence: dict[str, Any] | None = None) -> dict[str, Any]:
        with self._locked():
            if not outcome:
                raise StudentError("Outcome is required")
            event = {"event": "outcome", "hypothesis_id": hypothesis_id,
                     "outcome": outcome, "evidence": evidence or {}, "created_at": _now()}
            self._record_hypothesis_event(event)
            profile = self.mastery_profile()
            for claim in profile["unverified_claims"]:
                if claim["hypothesis_id"] == hypothesis_id:
                    claim["status"] = "outcome_recorded"
                    claim["outcome"] = outcome
            self._write_mastery(profile)
            return event

    def mastery_profile(self) -> dict[str, Any]:
        return json.loads((self.workspace / "mastery.json").read_text(encoding="utf-8"))

    def _write_mastery(self, profile: dict[str, Any]) -> None:
        _atomic_write_json(self.workspace / "mastery.json", profile)

    def _lesson_task(self, lesson: dict[str, Any]) -> M43Task:
        return M43Task(
            id=lesson["lesson_id"], family=lesson["family"], regime="lesson",
            prompt=lesson["prompt"], answer=lesson["answer"])

    def evaluate_lessons(self, lesson_ids: list[str] | None = None) -> dict[str, Any]:
        lessons = self._lessons()
        if lesson_ids is not None:
            keep = set(lesson_ids)
            lessons = [item for item in lessons if item["lesson_id"] in keep]
        if not lessons:
            return {"accuracy": 0.0, "correct": 0, "total": 0,
                    "by_family": {}, "split": "training_memorization"}
        examples = [encode_text_pair(self.tokenizer, self._lesson_task(lesson),
                                     lesson["prompt"], lesson["answer"], CONTEXT_LENGTH)
                    for lesson in lessons]
        return self._evaluate_examples(examples, "training_memorization")

    def evaluate_development(self) -> dict[str, Any]:
        """Evaluate fresh teacher-visible development diagnostics only."""
        with self._locked():
            counter = int(self.state.get("development_diagnostic_counter", 0))
            digest = hashlib.sha256(
                f"{self.state['seed']}|fresh-development|{counter}".encode()).hexdigest()
            seed = int(digest[:8], 16) % (2 ** 31 - 1)
            tasks = generate_tasks("development", seed, {"pattern": 8, "sequence": 8})
            flat = [task for items in tasks.values() for task in items]
            rng = random.Random(seed ^ 0x5A5A5A)
            for difficulty in (1, 2, 3):
                for index in range(4):
                    prompt, answer = _arithmetic_candidate(rng, difficulty)
                    flat.append(M43Task(
                        id=f"development-arithmetic-d{difficulty}-{index}",
                        family="arithmetic", regime=f"difficulty_{difficulty}",
                        prompt=prompt, answer=answer))
                    prompt, answer = _rule_composition_candidate(rng, difficulty)
                    flat.append(M43Task(
                        id=f"development-rule_composition-d{difficulty}-{index}",
                        family="rule_composition", regime=f"difficulty_{difficulty}",
                        prompt=prompt, answer=answer))
            submitted_hashes = set()
            for lesson in self._lessons():
                submitted_hashes.add(self._prompt_hash(lesson["prompt"]))
                submitted_hashes.add(self._normalized_prompt_hash(lesson["prompt"]))
            reserved = set(self.state.setdefault("reserved_evaluation_prompts", []))
            fresh, skipped = [], 0
            for task in flat:
                exact_hash = self._prompt_hash(task.prompt)
                norm_hash = self._normalized_prompt_hash(task.prompt)
                if exact_hash in submitted_hashes or norm_hash in submitted_hashes:
                    skipped += 1
                    continue
                fresh.append(task)
                reserved.add(exact_hash)
                reserved.add(norm_hash)
            flat = fresh
            self.state["reserved_evaluation_prompts"] = sorted(reserved)
            self.state["development_diagnostic_counter"] = counter + 1
            _atomic_write_json(self.state_path, self.state)
        examples = [encode_text_pair(self.tokenizer, task, task.prompt,
                                     task.answer, CONTEXT_LENGTH) for task in flat]
        result = self._evaluate_examples(examples, "development")
        result["diagnostic_seed"] = seed
        result["excluded_training_overlap"] = skipped
        return result

    def diagnose_failures(self, limit: int = 8) -> list[dict[str, Any]]:
        result = self.evaluate_development()
        return result["failures"][:limit]

    def learning_curves(self) -> list[dict[str, Any]]:
        return list(self.state["history"])

    def _evaluate_examples(self, examples, split: str) -> dict[str, Any]:
        if split in ("audit", "final", "independent"):
            raise AuditAccessError("Independent audit/final evaluation is inaccessible")
        assert self.model is not None
        self.model.eval()
        correct = 0
        by_family: dict[str, dict[str, int]] = {}
        failures = []
        for example in examples:
            generated, _ = greedy_answer(
                self.model, self.tokenizer, example.prompt, 16)
            predicted = generated.strip() if generated is not None else None
            ok = predicted == example.task.answer.strip()
            bucket = by_family.setdefault(example.task.family, {"correct": 0, "total": 0})
            bucket["total"] += 1
            if ok:
                correct += 1
                bucket["correct"] += 1
            elif len(failures) < 8:
                failures.append({"id": example.task.id, "prompt": example.prompt,
                                 "expected": example.task.answer, "generated": generated})
        branch = self.state["active_branch"]
        result = {
            "split": split, "checkpoint": self._loaded_version, "branch": branch,
            "accuracy": correct / len(examples) if examples else 0.0,
            "correct": correct, "total": len(examples),
            "by_family": {
                family: {"correct": v["correct"], "total": v["total"],
                         "accuracy": v["correct"] / max(v["total"], 1)}
                for family, v in sorted(by_family.items())},
            "failures": failures,
        }
        profile = self.mastery_profile()
        target = ("training_memorization" if split == "training_memorization"
                  else "development_performance")
        for family, values in result["by_family"].items():
            profile[target][family] = {
                "accuracy": values["accuracy"], "correct": values["correct"],
                "total": values["total"], "mastered": values["accuracy"] >= MASTERY_THRESHOLD,
                "evidence_checkpoint": self._loaded_version, "branch": branch,
                "split": split, "updated_at": _now(),
            }
        profile["evidence"].append({
            "kind": split, "split": split, "checkpoint": self._loaded_version,
            "branch": branch, "accuracy": result["accuracy"],
            "total": result["total"], "at": _now()})
        self._write_mastery(profile)
        result["mastery_section"] = target
        return result

    # ------------------------------------------------------------------
    # Gradients and continuing training
    # ------------------------------------------------------------------
    def inspect_gradients(self, lesson_ids: list[str] | None = None) -> dict[str, Any]:
        lessons = self._lessons()
        if lesson_ids is not None:
            keep = set(lesson_ids)
            lessons = [item for item in lessons if item["lesson_id"] in keep]
        if not lessons:
            raise StudentError("No lessons available for gradient inspection")
        assert self.model is not None
        example = encode_text_pair(
            self.tokenizer, self._lesson_task(lessons[0]),
            lessons[0]["prompt"], lessons[0]["answer"], CONTEXT_LENGTH)
        self.model.train()
        self.model.zero_grad(set_to_none=True)
        x = example.x.unsqueeze(0).to(self.device)
        y = example.y.unsqueeze(0).to(self.device)
        _, loss = self.model(x, y)
        if not torch.isfinite(loss):
            raise StudentError("Non-finite gradient-inspection loss")
        loss.backward()
        groups: dict[str, list[float]] = {}
        total_sq = 0.0
        missing = []
        preds = []
        for name, param in self.model.named_parameters():
            preds.append(f"{name}:{list(param.shape)}")
            if param.grad is None:
                missing.append(name)
                continue
            grad = param.grad.detach()
            value = float(grad.norm())
            group = "tok_emb" if name.startswith("tok_emb") else (
                "blocks" if name.startswith("blocks") else (
                    "ln_f" if name.startswith("ln_f") else "head"))
            groups.setdefault(group, []).append(value)
            total_sq += float((grad ** 2).sum())
        self.model.zero_grad(set_to_none=True)
        return {
            "loss": float(loss.detach().cpu()),
            "total_grad_norm": math.sqrt(total_sq),
            "group_max_grad_norm": {k: max(v) for k, v in groups.items()},
            "missing_grads": missing,
            "parameter_shapes": preds,
            "checkpoint": self._loaded_version,
        }

    def _workspace_size_mb(self) -> float:
        total = 0
        for path in self.workspace.rglob("*"):
            if path.is_file():
                total += path.stat().st_size
        return total / (1024 * 1024)

    def train(self, *, max_steps: int, max_parameter_tokens: float,
              max_wall_seconds: float, lesson_ids: list[str] | None = None,
              batch_size: int = 4, learning_rate: float = 0.001,
              weight_decay: float = 0.01) -> dict[str, Any]:
        with self._locked():
            if max_steps <= 0 or max_parameter_tokens <= 0 or max_wall_seconds <= 0:
                raise BudgetError(
                    "Training requires positive explicit step, parameter-token and wall budgets")
            budget = self.state.get("student_budget")
            if not budget:
                raise BudgetError("Configure cumulative student budget before training")
            lessons = self._lessons()
            if lesson_ids is not None:
                keep = set(lesson_ids)
                lessons = [item for item in lessons if item["lesson_id"] in keep]
            if not lessons:
                raise StudentError("No verified lessons available for training")
            examples = [encode_text_pair(self.tokenizer, self._lesson_task(lesson),
                                         lesson["prompt"], lesson["answer"], CONTEXT_LENGTH)
                        for lesson in lessons]
            assert self.model is not None and self.optimizer is not None
            cumulative = self.state["cumulative"]
            remaining_updates = int(budget["max_total_optimizer_updates"]) - int(
                cumulative["optimizer_updates"])
            if remaining_updates <= 0:
                raise BudgetError("Cumulative optimizer-update budget exhausted")
            remaining_param = float(budget["max_total_parameter_tokens"]) - float(
                cumulative["parameter_tokens"])
            remaining_input = int(budget["max_total_input_tokens"]) - int(
                cumulative["input_tokens"])
            remaining_wall = float(budget["max_total_wall_seconds"]) - float(
                cumulative["wall_seconds"])
            if remaining_wall <= 0:
                raise BudgetError("Cumulative wall budget exhausted")
            batch = min(int(batch_size), len(examples))
            projected_param_per_update = float(self.model.param_count()) * batch * CONTEXT_LENGTH
            projected_input_per_update = batch * CONTEXT_LENGTH
            if projected_param_per_update > remaining_param:
                raise BudgetError("Projected single update exceeds cumulative parameter-token budget")
            if projected_input_per_update > remaining_input:
                raise BudgetError("Projected single update exceeds cumulative input-token budget")
            if process_rss_mb() and process_rss_mb() > float(budget["max_process_memory_mb"]):
                raise BudgetError("Process memory budget already exceeded")
            if self._workspace_size_mb() > float(budget["max_disk_mb"]):
                raise BudgetError("Workspace disk budget already exceeded")
            self.model.train()
            start = time.perf_counter()
            effective_wall = min(float(max_wall_seconds), remaining_wall)
            effective_steps = min(int(max_steps), remaining_updates)
            steps_done = token_count = 0
            parameter_tokens = 0.0
            flops = 0.0
            losses = []
            grad_norms = []
            stop_reason = "step_cap"
            if torch.cuda.is_available() and self.device.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
            for step in range(1, effective_steps + 1):
                if steps_done > 0 and parameter_tokens >= max_parameter_tokens:
                    stop_reason = "parameter_token_budget"
                    break
                if time.perf_counter() - start >= effective_wall:
                    stop_reason = "wall_budget"
                    break
                if parameter_tokens + projected_param_per_update > float(max_parameter_tokens):
                    stop_reason = "parameter_token_budget"
                    break
                if step > 1 and (cumulative["parameter_tokens"] + parameter_tokens
                                 + projected_param_per_update >
                                 float(budget["max_total_parameter_tokens"])):
                    stop_reason = "cumulative_parameter_token_budget"
                    break
                if step > 1 and (cumulative["input_tokens"] + token_count
                                 + projected_input_per_update >
                                 int(budget["max_total_input_tokens"])):
                    stop_reason = "cumulative_input_token_budget"
                    break
                if process_rss_mb() and process_rss_mb() > float(budget["max_process_memory_mb"]):
                    stop_reason = "process_memory_budget"
                    break
                indices = [random.randrange(len(examples)) for _ in range(batch)]
                x = torch.stack([examples[i].x for i in indices]).to(self.device)
                y = torch.stack([examples[i].y for i in indices]).to(self.device)
                for group in self.optimizer.param_groups:
                    group["lr"] = learning_rate
                    group["weight_decay"] = weight_decay
                self.optimizer.zero_grad(set_to_none=True)
                _, loss = self.model(x, y)
                if not torch.isfinite(loss):
                    raise StudentError("Non-finite student training loss")
                loss.backward()
                grad_norm = float(torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0))
                self.optimizer.step()
                steps_done = step
                losses.append(float(loss.detach().cpu()))
                grad_norms.append(grad_norm)
                token_count += int(x.numel())
                parameter_tokens += float(self.model.param_count()) * int(x.numel())
                flops += training_flops_proxy(
                    self.model, int(x.numel()),
                    int(x.shape[0]) * int(x.shape[1]) * int(x.shape[1]))
            elapsed = time.perf_counter() - start
            peak_device = (torch.cuda.max_memory_allocated() / (1024 * 1024)
                           if torch.cuda.is_available() and self.device.type == "cuda" else 0.0)
            rss = process_rss_mb() or 0.0
            history_entry = {
                "session": len(self.state["history"]) + 1,
                "started_from": self._loaded_version,
                "steps": steps_done, "max_steps": max_steps,
                "stop_reason": stop_reason,
                "losses": losses, "grad_norms": grad_norms,
                "loss_first": losses[0] if losses else None,
                "loss_last": losses[-1] if losses else None,
                "input_tokens": token_count,
                "parameter_tokens": parameter_tokens,
                "estimated_flops": flops,
                "wall_seconds": elapsed,
                "peak_device_memory_mb": peak_device,
                "process_memory_mb": rss,
                "budgets": {
                    "max_steps": max_steps,
                    "max_parameter_tokens": max_parameter_tokens,
                    "max_wall_seconds": max_wall_seconds,
                },
                "lesson_ids": [lesson["lesson_id"] for lesson in lessons],
                "created_at": _now(),
            }
            lineage = self._save_checkpoint(
                label="training_session", lesson_ids=history_entry["lesson_ids"],
                extra={"session": history_entry["session"]})
            history_entry["checkpoint_version"] = lineage["version_id"]
            self.state["history"].append(history_entry)
            cumulative["optimizer_updates"] = int(cumulative["optimizer_updates"]) + steps_done
            cumulative["input_tokens"] = int(cumulative["input_tokens"]) + token_count
            cumulative["parameter_tokens"] = float(cumulative["parameter_tokens"]) + parameter_tokens
            cumulative["estimated_flops"] = float(cumulative["estimated_flops"]) + flops
            cumulative["wall_seconds"] = float(cumulative["wall_seconds"]) + elapsed
            cumulative["peak_device_memory_mb"] = max(
                float(cumulative["peak_device_memory_mb"]), peak_device)
            cumulative["peak_process_memory_mb"] = max(
                float(cumulative["peak_process_memory_mb"]), rss)
            _atomic_write_json(self.state_path, self.state)
            if self._workspace_size_mb() > float(budget["max_disk_mb"]):
                raise BudgetError("Workspace disk budget exceeded after checkpoint publication")
            return history_entry

    # ------------------------------------------------------------------
    # Disabled future graph interfaces
    # ------------------------------------------------------------------
    def propose_graph_growth(self, *args, **kwargs):
        raise NotImplementedError("Teacher-directed graph growth is disabled in T1")

    def propose_pruning(self, *args, **kwargs):
        raise NotImplementedError("Teacher-directed pruning is disabled in T1")

    def propose_selective_freezing(self, *args, **kwargs):
        raise NotImplementedError("Teacher-directed selective freezing is disabled in T1")
