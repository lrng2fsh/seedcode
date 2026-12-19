"""Simple terminal dashboard for SeedCode experiments."""
from __future__ import annotations

import json
import os
import logging
from pathlib import Path
from typing import Any, Optional

from seedcode.lineage.tracker import LineageTracker
from seedcode.core.registry import ExperimentRegistry

logger = logging.getLogger(__name__)


def clear_screen() -> None:
    os.system("cls" if os.name == "nt" else "clear")


def colored(text: str, color: str) -> str:
    """ANSI color helper."""
    colors = {
        "green": "\033[92m", "red": "\033[91m", "yellow": "\033[93m",
        "cyan": "\033[96m", "magenta": "\033[95m", "bold": "\033[1m",
        "dim": "\033[2m", "reset": "\033[0m",
    }
    return f"{colors.get(color, '')}{text}{colors['reset']}"


def bar_chart(value: float, max_val: float, width: int = 30) -> str:
    """Render a horizontal bar."""
    filled = max(1, int((value / max(max_val, 1e-6)) * width))
    return colored("█" * filled, "green") + colored("░" * (width - filled), "dim")


def render_header() -> str:
    return colored("""
╔═══════════════════════════════════════════════╗
║          SeedCode Dashboard                   ║
╚═══════════════════════════════════════════════╝
""", "cyan")


def render_summary(tracker: LineageTracker) -> str:
    """Render experiment summary."""
    s = tracker.summary()
    if not s or s.get("total", s.get("total_individuals", 0)) == 0:
        return colored("  No data loaded.\n", "yellow")
    best = s['best_fitness']
    worst = s['worst_fitness']
    lines = [
        colored("  Summary", "bold"),
        f"  Total individuals: {s['total_individuals']}",
        f"  Generations:       {s['num_generations']}",
        f"  Best fitness:      {colored(f'{best:.4f}', 'green')}",
        f"  Avg fitness:       {s['avg_fitness']:.4f}",
        f"  Worst fitness:     {colored(f'{worst:.4f}', 'red')}",
    ]
    return "\n".join(lines) + "\n"


def render_generation_table(tracker: LineageTracker, gen: int) -> str:
    """Render a generation as a table."""
    members = tracker.get_generation(gen)
    if not members:
        return f"  No individuals in generation {gen}\n"
    members.sort(key=lambda r: r.get("fitness_score", 0), reverse=True)
    max_fit = max(m.get("fitness_score", 0) for m in members)

    lines = [colored(f"\n  Generation {gen} ({len(members)} individuals)", "bold")]
    lines.append(f"  {'ID':<12} {'Fitness':>10}  {'Bar':<32} {'Mutations'}")
    lines.append(f"  {'─'*12} {'─'*10}  {'─'*32} {'─'*30}")

    for m in members:
        fid = m["id"][:10]
        fitness = m.get("fitness_score", 0)
        muts = m.get("mutation_history", [])
        mut_str = ", ".join(muts[:2]) if muts else "—"
        bar = bar_chart(fitness, max_fit)
        lines.append(f"  {fid:<12} {fitness:>10.4f}  {bar} {mut_str}")

    return "\n".join(lines) + "\n"


def render_top_individuals(tracker: LineageTracker, n: int = 5) -> str:
    """Render top-n leaderboard."""
    best = tracker.get_best(n)
    if not best:
        return ""
    lines = [colored(f"\n  Top {n} Individuals", "bold")]
    lines.append(f"  {'Rank':<6} {'ID':<12} {'Gen':>5} {'Fitness':>10} {'Mutations'}")
    lines.append(f"  {'─'*6} {'─'*12} {'─'*5} {'─'*10} {'─'*30}")

    for i, b in enumerate(best, 1):
        fid = b["id"][:10]
        gen = b.get("generation", "?")
        fitness = b.get("fitness_score", 0)
        muts = b.get("mutation_history", [])
        mut_str = ", ".join(muts[:2]) if muts else "—"
        rank_color = "green" if i == 1 else "yellow" if i <= 3 else "reset"
        lines.append(f"  {colored(f'#{i}', rank_color):<15} {fid:<12} {gen:>5} {fitness:>10.4f} {mut_str}")

    return "\n".join(lines) + "\n"


def render_fitness_trend(tracker: LineageTracker) -> str:
    """Render fitness trend across generations as sparkline."""
    generations = sorted(set(r.get("generation", 0) for r in tracker.records.values()))
    if not generations:
        return ""

    lines = [colored("\n  Fitness Trend (best per generation)", "bold")]
    best_per_gen: list[float] = []
    for gen in generations:
        members = tracker.get_generation(gen)
        best = max((m.get("fitness_score", 0) for m in members), default=0)
        best_per_gen.append(best)

    max_fit = max(best_per_gen) if best_per_gen else 1
    for gen, fit in zip(generations, best_per_gen):
        bar = bar_chart(fit, max_fit, width=40)
        trend = ""
        if gen > 0:
            prev = best_per_gen[gen - 1] if gen - 1 < len(best_per_gen) else 0
            if fit > prev:
                trend = colored(" ▲", "green")
            elif fit < prev:
                trend = colored(" ▼", "red")
            else:
                trend = colored(" ─", "yellow")
        lines.append(f"  Gen {gen:>3}: {bar} {fit:.4f}{trend}")

    return "\n".join(lines) + "\n"


def render_exam_trend(tracker: LineageTracker) -> str:
    """Development examination trend, grouped by comparable suite and protocol."""
    groups = {}
    for r in tracker.records.values():
        m = r.get("eval_metrics") or {}
        if m.get("functional_score") is None:
            continue
        key = (m.get("exam_suite_id"), m.get("exam_protocol"))
        if not all(key):
            continue
        groups.setdefault(key, {}).setdefault(r.get("generation", 0), []).append(m)
    if not groups:
        return ""
    lines = ["  Functional examination trend (development)"]
    for (suite, protocol), generations in sorted(groups.items()):
        lines.append(f"  Suite {suite[:12]} / {protocol}")
        for gen, members in sorted(generations.items()):
            scores = [m["functional_score"] for m in members]
            qualified = sum(m.get("exam_qualified") is True for m in members)
            lines.append(f"  Gen {gen:>3}: best {max(scores):.1%}, "
                         f"avg {sum(scores)/len(scores):.1%}, qualified {qualified}/{len(scores)}")
    return "\n".join(lines) + "\n"


def run_dashboard(lineage_path: Optional[str] = None, db_path: Optional[str] = None) -> None:
    """Run the interactive terminal dashboard."""
    tracker = LineageTracker()

    if lineage_path and Path(lineage_path).exists():
        tracker = LineageTracker.load_json(lineage_path)
    elif db_path and Path(db_path).exists():
        with ExperimentRegistry(db_path) as reg:
            for gen in reg.generations():
                for record in reg.get_generation(gen):
                    tracker.records[record["id"]] = record

    if not tracker.records:
        print(colored("No experiment data found. Run an evolution first.", "yellow"))
        return

    while True:
        clear_screen()
        print(render_header())
        print(render_summary(tracker))
        print(render_fitness_trend(tracker))
        print(render_exam_trend(tracker))
        print(render_top_individuals(tracker))

        print(colored("\n  Commands:", "bold"))
        print("  [g N]  Show generation N")
        print("  [i ID] Show individual details")
        print("  [a]    Show all generations")
        print("  [q]    Quit\n")

        try:
            cmd = input(colored("  > ", "cyan")).strip()
        except (EOFError, KeyboardInterrupt):
            break

        if cmd == "q":
            break
        elif cmd == "a":
            clear_screen()
            gens = sorted(set(r.get("generation", 0) for r in tracker.records.values()))
            for g in gens:
                print(render_generation_table(tracker, g))
            input("\n  Press Enter to continue...")
        elif cmd.startswith("g "):
            try:
                gen = int(cmd.split()[1])
                clear_screen()
                print(render_generation_table(tracker, gen))
                input("\n  Press Enter to continue...")
            except (ValueError, IndexError):
                pass
        elif cmd.startswith("i "):
            ind_id = cmd.split()[1]
            # Fuzzy match on prefix
            matches = [r for rid, r in tracker.records.items() if rid.startswith(ind_id)]
            if matches:
                clear_screen()
                print(json.dumps(matches[0], indent=2, default=str))
                input("\n  Press Enter to continue...")
