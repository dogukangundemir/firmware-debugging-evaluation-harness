"""Case catalogue, fault selection, compilation, core capture and ground truth."""

import json
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

CASE_DIR = Path(__file__).parent / "cases"
SOURCES = {"timer": "timer.c", "sensor": "sensor.cpp", "link": "link.c"}
_CONDITION = re.compile(r"#if FAULT (==|!=) (\d+)")


@dataclass(frozen=True)
class Case:
    """One program with one fault flag; flag 0 selects the fault-free program."""

    program: str
    flag: int

    @property
    def case_id(self) -> str:
        return f"{self.program}-{self.flag}"

    @property
    def source_name(self) -> str:
        return SOURCES[self.program]


@dataclass(frozen=True)
class Truth:
    """Expected answer and expected crash of a case. Never passed to a strategy."""

    function: str
    line: int
    fault_class: str
    signal: str
    crash_function: str


ALL_CASES = [Case(program, flag) for program in SOURCES for flag in range(1, 5)]


def render_source(case: Case) -> str:
    """Resolve the FAULT conditions so that neither source nor symbols show the flag."""
    kept, inside, active = [], False, True
    for line in (CASE_DIR / case.source_name).read_text(encoding="utf-8").splitlines():
        directive = line.strip()
        if match := _CONDITION.fullmatch(directive):
            inside, active = True, (case.flag == int(match[2])) == (match[1] == "==")
        elif inside and directive == "#else":
            active = not active
        elif inside and directive == "#endif":
            inside, active = False, True
        elif active:
            kept.append(line)
    return "\n".join(kept) + "\n"


def load_truth(case: Case) -> Truth:
    """Load the ground truth and locate its line in the rendered source."""
    records = json.loads((CASE_DIR / "ground_truth.json").read_text(encoding="utf-8"))
    record = records[case.case_id]
    text = record.pop("line_text")
    lines = [line.strip() for line in render_source(case).splitlines()]
    if lines.count(text) != 1:
        raise ValueError(f"{case.case_id}: '{text}' must occur exactly once")
    return Truth(line=lines.index(text) + 1, **record)


def run_tool(command: list[str], directory: Path) -> subprocess.CompletedProcess[str]:
    """Run a build or debugger command without a terminal and without symbol downloads."""
    environment = {k: v for k, v in os.environ.items() if k != "DEBUGINFOD_URLS"}
    return subprocess.run(
        command, cwd=directory, env=environment | {"LC_ALL": "C"}, stdin=subprocess.DEVNULL,
        capture_output=True, text=True, errors="replace", timeout=60, start_new_session=True,
    )


def build(case: Case, directory: Path) -> Path:
    """Compile a case with debug symbols and return the program path."""
    directory.mkdir(parents=True, exist_ok=True)
    (directory / case.source_name).write_text(render_source(case), encoding="utf-8")
    compiler = ["g++", "-std=c++17"] if case.program == "sensor" else ["gcc", "-std=c11"]
    result = run_tool([*compiler, "-g", "-O0", "-o", "firmware", case.source_name], directory)
    if result.returncode != 0:
        raise RuntimeError(f"{case.case_id} does not compile:\n{result.stderr}")
    return directory / "firmware"


def capture_core(directory: Path) -> None:
    """Run the program under GDB until it crashes and save the core."""
    (directory / "core.bin").unlink(missing_ok=True)
    setup = ["-iex", "set auto-load off", "-ex", "set startup-with-shell off"]
    steps = ["-ex", "run", "-ex", "generate-core-file core.bin", "./firmware"]
    result = run_tool(["gdb", "-nx", "-batch", *setup, *steps], directory)
    if not (directory / "core.bin").is_file():
        raise RuntimeError(f"no core was written:\n{result.stdout}\n{result.stderr}")
