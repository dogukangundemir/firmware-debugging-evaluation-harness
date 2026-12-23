"""Read-only GDB access to a saved core: command allowlist, sessions and output parsing."""

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

from harness.corpus import run_tool

TRACE_TAIL = 12
_MARKER = "@@harness@@"
_NAME = r"[A-Za-z_]\w*"
_VARIABLE = rf"\*?{_NAME}(?:(?:->|\.){_NAME}|\[(?:\d+|{_NAME})\])*"
_UNITS_UP_TO_64 = r"(?:[1-9]|[1-5]\d|6[0-4])"
_ALLOWED = re.compile(
    r"(?:backtrace|bt)(?: \d{1,2})?|frame(?: \d{1,2})?|info (?:locals|args)"
    rf"|(?:print|p)(?:/[xdc])? {_VARIABLE}"
    rf"|x/{_UNITS_UP_TO_64}[xduc][bhwg]? (?:0x[0-9a-fA-F]{{1,16}}|&?{_VARIABLE})"
    rf"|list(?: (?:\d{{1,5}}|{_NAME}(?:::{_NAME})?))?",
    re.ASCII,
)
_FRAME = re.compile(r"#(\d+)\s+(?:0x[0-9a-f]+ in )?(.+?) \((.*)\)(?: at (.+):(\d+)| from .+)?")


class CommandRejected(ValueError):
    """The requested debugger command is outside the allowlist."""


def check_command(command: str) -> str:
    """Return the command with single spaces, or raise CommandRejected."""
    cleaned = " ".join(command.split())
    if not _ALLOWED.fullmatch(cleaned):
        raise CommandRejected(
            "Rejected. Allowed: backtrace, frame N, info locals, info args, print VARIABLE, "
            "x/COUNTxw ADDRESS with COUNT up to 64, list LINE or list FUNCTION."
        )
    return cleaned


@dataclass(frozen=True)
class Frame:
    """One parsed stack frame."""

    number: int
    function: str
    arguments: str
    file: str | None
    line: int | None


def parse_backtrace(text: str) -> list[Frame]:
    """Parse the output of the GDB command backtrace."""
    frames = []
    for row in text.splitlines():
        if match := _FRAME.fullmatch(row.strip()):
            number, function, arguments, file, line = match.groups()
            frames.append(Frame(int(number), function, arguments, file, line and int(line)))
    return frames


def parse_variables(text: str) -> dict[str, str]:
    """Parse the output of info locals or info args."""
    return dict(re.findall(r"^(\w+) = (.*)$", text, re.MULTILINE))


def parse_symbols(text: str, source_name: str) -> list[tuple[int, str]]:
    """Parse the functions of one source file from the output of info functions."""
    symbols, selected = [], False
    for row in text.splitlines():
        if row.startswith("File "):
            selected = Path(row[5:].rstrip(":")).name == source_name
        elif selected and (match := re.fullmatch(r"(\d+):\s+(.+);", row)):
            symbols.append((int(match[1]), match[2]))
    return sorted(symbols)


def _run_gdb(directory: Path, command: str, frame: int) -> tuple[str, str]:
    """Open the core in a fresh GDB and return the loading text and the command output."""
    steps = ["set width 0", "file firmware", "core-file core.bin", f"frame {frame}"]
    steps += [f"echo \\n{_MARKER}\\n", command]
    options = [part for step in steps for part in ("-ex", step)]
    result = run_tool(["gdb", "-nx", "-batch", "-iex", "set auto-load off", *options], directory)
    loading, _, output = result.stdout.partition(f"{_MARKER}\n")
    errors = [row for row in result.stderr.splitlines() if row.strip()] or ["No output."]
    return loading, output.strip() or errors[-1]


@dataclass
class Session:
    """A saved core, or the recorded GDB output of one when no directory is given."""

    source_name: str
    source: str
    signal: str
    trace: list[str]
    transcript: dict[str, str] = field(default_factory=dict)
    directory: Path | None = None

    @classmethod
    def open_core(cls, directory: Path, source_name: str) -> "Session":
        """Open the core in a build directory and read its signal and trace."""
        loading, _ = _run_gdb(directory, "frame", 0)
        match = re.search(r"terminated with signal (SIG\w+)", loading)
        if match is None:
            raise RuntimeError(f"the core has no readable signal:\n{loading}")
        source = (directory / source_name).read_text(encoding="utf-8")
        trace = (directory / "trace.log").read_text(encoding="utf-8").splitlines()
        return cls(source_name, source, match[1], trace, directory=directory)

    @classmethod
    def load(cls, path: Path) -> "Session":
        """Load a recording."""
        return cls(**json.loads(path.read_text(encoding="utf-8")))

    def save(self, path: Path) -> None:
        """Write everything that was queried so far as a recording."""
        path.parent.mkdir(parents=True, exist_ok=True)
        record = asdict(self) | {"directory": None}
        path.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")

    def query(self, command: str, frame: int = 0) -> str:
        """Run one command with the given frame selected."""
        key = f"{frame}|{command}"
        if self.directory is None:
            return self.transcript.get(key, "Not available in the recording.")
        self.transcript[key] = _run_gdb(self.directory, command, frame)[1]
        return self.transcript[key]

    def firmware_frames(self) -> list[Frame]:
        """Return the frames that belong to the firmware source, without library frames."""
        frames = parse_backtrace(self.query("backtrace"))
        return [f for f in frames if f.file and Path(f.file).name == self.source_name]

    def symbols(self) -> list[tuple[int, str]]:
        """Return the first line and the signature of every firmware function."""
        return parse_symbols(self.query("info functions -n"), self.source_name)

    def variables(self, frame: int) -> dict[str, str]:
        """Return arguments, locals and the objects that pointer arguments refer to."""
        arguments = parse_variables(self.query("info args", frame))
        variables = arguments | parse_variables(self.query("info locals", frame))
        for name, value in arguments.items():
            if re.fullmatch(r"(?:\(.+\) )?0x[1-9a-f][0-9a-f]*", value):
                printed = self.query(f"print *{name}", frame)
                variables[f"*{name}"] = printed.partition(" = ")[2] or printed
        return variables
