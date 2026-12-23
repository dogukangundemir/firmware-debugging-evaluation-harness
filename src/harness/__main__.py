"""Compare structured debug data with debugger access for root cause analysis."""

import argparse
import platform
import subprocess
import time
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

from harness.corpus import ALL_CASES, Case, build, capture_core, load_truth
from harness.debugger import Session
from harness.grading import grade, summarise
from harness.model import (
    MODEL_DIR, MODEL_REVISION, Budget, LanguageModel, LocalModel, ScriptedModel,
)
from harness.report import write_results
from harness.strategies import run_baseline, run_debugger, run_structured, structured_prompt

SMOKE_CASES = ("timer-1", "sensor-1")
TIME_LIMIT_S = 780.0


def record_case(case: Case, build_dir: Path, recordings: Path) -> Session:
    """Build a case, save its core and record the GDB output that replay needs."""
    directory = build_dir.resolve() / case.case_id
    build(case, directory)
    capture_core(directory)
    session = Session.open_core(directory, case.source_name)
    structured_prompt(session)
    for command in ScriptedModel.commands:
        session.query(command)
    session.save(recordings / f"{case.case_id}.json")
    return session


def evaluate_case(
    case: Case, session: Session, model: LanguageModel, budget: Budget
) -> list[dict[str, Any]]:
    """Run the three strategies on one case, then grade them."""
    timed = []
    for name, strategy in (
        ("structured", lambda: run_structured(session, model, budget)),
        ("debugger", lambda: run_debugger(session, model, budget)),
        ("baseline", lambda: run_baseline(session)),
    ):
        started = time.perf_counter()
        attempt = strategy()
        timed.append((name, attempt, time.perf_counter() - started))
    truth = load_truth(case)
    return [
        {"case": case.case_id, "strategy": name, "latency_s": latency} | asdict(attempt)
        | {"answer": attempt.answer.model_dump()} | grade(attempt.answer, truth)
        for name, attempt, latency in timed
    ]


def _first_line(*command: str) -> str:
    try:
        output = subprocess.run(command, capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return "unavailable"
    return output.partition("\n")[0]


def _processor() -> str:
    path = Path("/proc/cpuinfo")
    rows = path.read_text(encoding="utf-8").splitlines() if path.is_file() else []
    names = [row.partition(":")[2].strip() for row in rows if row.startswith("model name")]
    return names[0] if names else platform.machine()


def run_study(
    cases: list[Case], open_session: Callable[[Case], Session], model: LanguageModel,
    budget: Budget, output: Path, mode: str,
) -> dict[str, Any]:
    """Evaluate the cases until the time limit and write the results."""
    started, records, completed = time.perf_counter(), [], 0
    for case in cases:
        if completed and time.perf_counter() - started > TIME_LIMIT_S:
            print("Time limit reached; the remaining cases are not evaluated.")
            break
        records += evaluate_case(case, open_session(case), model, budget)
        completed += 1
        print(f"{case.case_id}: done after {time.perf_counter() - started:.0f} s", flush=True)
    environment = {
        "mode": mode, "model": model.name, "processor": _processor(),
        "model_revision": None if model.name == ScriptedModel.name else MODEL_REVISION,
        "python": platform.python_version(), "gdb": _first_line("gdb", "--version"),
        "gcc": _first_line("gcc", "--version"),
        "commit": _first_line(
            "git", "describe", "--always", "--dirty", "--abbrev=40", "--exclude=*"
        ),
        "budget": asdict(budget), "cases_planned": len(cases), "cases_completed": completed,
        "duration_s": time.perf_counter() - started,
    }
    results = {"environment": environment, "summary": summarise(records), "cases": records}
    write_results(results, output)
    print(f"Results written to {output}")
    return results


def main(arguments: list[str] | None = None) -> int:
    """Parse the command line and run the study."""
    parser = argparse.ArgumentParser(prog="harness", description=__doc__)
    parser.add_argument("command", choices=("run",))
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--smoke", action="store_true", help="use two cases")
    modes.add_argument("--replay", action="store_true", help="use recordings and a scripted model")
    defaults = {"model": MODEL_DIR, "output": "results", "recordings": "recordings",
                "build": "build"}
    for name, default in defaults.items():
        parser.add_argument(f"--{name}", type=Path, default=Path(default), metavar="FOLDER")
    options = parser.parse_args(arguments)
    if options.replay:
        paths = {case: options.recordings / f"{case.case_id}.json" for case in ALL_CASES}
        cases = [case for case, path in paths.items() if path.is_file()]
        if not cases:
            parser.error("no recordings found; a run or a smoke run writes them")
        run_study(cases, lambda case: Session.load(paths[case]), ScriptedModel(), Budget(),
                  options.output / "replay", "replay")
        return 0
    cases = [c for c in ALL_CASES if not options.smoke or c.case_id in SMOKE_CASES]
    output = options.output / "smoke" if options.smoke else options.output
    run_study(cases, lambda case: record_case(case, options.build, options.recordings),
              LocalModel(options.model), Budget(), output, "smoke" if options.smoke else "full")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
