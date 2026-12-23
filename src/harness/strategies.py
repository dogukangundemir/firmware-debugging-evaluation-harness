"""The three strategies and their shared answer format."""

import json
import re
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, ValidationError, field_validator

from harness.debugger import TRACE_TAIL, CommandRejected, Session, check_command
from harness.model import Budget, LanguageModel, Message, PromptTooLong, Tools

SKILL_FILE = Path(__file__).parent / "skills" / "root-cause-analysis" / "SKILL.md"
OUTPUT_HEAD, OUTPUT_TAIL = 400, 800
FAULT_CLASSES = (
    "null_pointer", "out_of_bounds_write", "use_after_free", "stale_index",
    "integer_wraparound", "invalid_state_transition",
)
ANSWER_FORMAT = (
    "You find the root cause of firmware crashes. Give the final answer as one JSON object and "
    'nothing else: {"function": "<name>", "line": <number>, "fault_class": "<class>"}. '
    f"The class is one of: {', '.join(FAULT_CLASSES)}. If the evidence is not enough, use "
    '"unknown" for function and fault_class and 0 for line.'
)
FINAL_NOTICE = "\nNo debugger calls are left. Reply now with the final JSON answer."
GDB_TOOL = {
    "name": "gdb",
    "description": "Run one read-only GDB command on the saved core: backtrace, frame N, "
    "info locals, info args, print VARIABLE, x/COUNTxw ADDRESS, list LINE, list FUNCTION.",
    "parameters": {
        "type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"],
    },
}
BASELINE_RULES = {
    "pause": "invalid_state_transition", "resume": "invalid_state_transition",
    "grant": "invalid_state_transition", "clear": "stale_index", "drop": "stale_index",
    "send": "use_after_free", "ack": "use_after_free",
}


class Answer(BaseModel):
    """The answer every strategy must give."""

    function: str
    line: int = Field(ge=0)
    fault_class: str

    @field_validator("fault_class")
    @classmethod
    def _known_class(cls, value: str) -> str:
        name = re.sub(r"[\s-]+", "_", value.strip().lower())
        if name not in (*FAULT_CLASSES, "unknown"):
            raise ValueError("unsupported fault class")
        return name


class ToolCall(BaseModel):
    """A debugger call requested by the model."""

    name: Literal["gdb"]
    arguments: dict[str, str]


def unknown_answer() -> Answer:
    """Return the abstention."""
    return Answer(function="unknown", line=0, fault_class="unknown")


@dataclass
class Attempt:
    """Answer and cost of one strategy on one case."""

    answer: Answer = field(default_factory=unknown_answer)
    outcome: str = "no_valid_answer"
    input_tokens: int = 0
    evaluated_tokens: int = 0
    output_tokens: int = 0
    tool_calls: int = 0
    invalid_calls: int = 0
    replies: list[str] = field(default_factory=list)

    def settle(self, answer: Answer) -> "Attempt":
        """Store a valid answer."""
        abstained = answer.function.strip().lower() == answer.fault_class == "unknown"
        self.answer, self.outcome = answer, "abstained" if abstained else "answered"
        return self


def parse_reply(text: str) -> Answer | ToolCall | None:
    """Return the first JSON object as an answer or a tool call, or None if it is neither."""
    for start in re.finditer(r"\{", text):
        try:
            value, _ = json.JSONDecoder().raw_decode(text, start.start())
        except (ValueError, RecursionError):
            continue
        try:
            return (ToolCall if "arguments" in value else Answer).model_validate(value)
        except ValidationError:
            return None
    return None


def system_message() -> Message:
    """Build the instructions shared by both model strategies."""
    guide = SKILL_FILE.read_text(encoding="utf-8").split("---", 2)[2].strip()
    return {"role": "system", "content": f"{ANSWER_FORMAT}\n\n{guide}"}


def structured_prompt(session: Session) -> str:
    """Render the parsed debug data as one prompt."""
    frames = session.firmware_frames()
    variables = session.variables(frames[0].number if frames else 0)
    sections = {
        "Signal": [session.signal],
        "Backtrace": [f"#{f.number} {f.function} ({f.arguments}) at {f.file}:{f.line}"
                      for f in frames],
        "Variables in the first frame": [f"{k} = {v}" for k, v in variables.items()],
        "Functions by line": [f"{line}: {name}" for line, name in session.symbols()],
        "Trace, oldest first": session.trace[-TRACE_TAIL:],
        f"Source of {session.source_name}": [
            f"{number} {row}" for number, row in enumerate(session.source.splitlines(), 1)
        ],
    }
    body = "\n\n".join(f"{title}:\n" + "\n".join(rows) for title, rows in sections.items())
    return f"{body}\n\nGive the root cause as the JSON answer."


def clip(output: str) -> str:
    """Shorten long debugger output in the middle; firmware frames are last in a backtrace."""
    if len(output) <= OUTPUT_HEAD + OUTPUT_TAIL:
        return output
    return f"{output[:OUTPUT_HEAD]}\n[truncated]\n{output[-OUTPUT_TAIL:]}"


def converse(
    session: Session, model: LanguageModel, prompt: str, tools: Tools, budget: Budget
) -> Attempt:
    """Ask until there is an answer; every other reply uses up one debugger call."""
    attempt, frame = Attempt(), 0
    messages = [system_message(), {"role": "user", "content": prompt}]
    for calls_left in range(budget.max_tool_calls, -1, -1):
        try:
            completion = model.complete(messages, tools, budget)
        except PromptTooLong:
            attempt.outcome = "over_budget"
            break
        attempt.input_tokens += completion.input_tokens
        attempt.evaluated_tokens += completion.evaluated_tokens
        attempt.output_tokens += completion.output_tokens
        attempt.replies.append(completion.text)
        reply = parse_reply(completion.text)
        if isinstance(reply, Answer):
            return attempt.settle(reply)
        if calls_left == 0:
            break
        try:
            if reply is None:
                raise CommandRejected("Invalid reply. Send one gdb tool call or the JSON answer.")
            attempt.tool_calls += 1
            command = check_command(reply.arguments.get("command", ""))
            result = clip(session.query(command, frame))
            if re.fullmatch(r"frame \d+", command) and result.startswith("#"):
                frame = int(command.split()[1])
        except CommandRejected as error:
            attempt.invalid_calls += 1
            result = str(error)
        result += FINAL_NOTICE if calls_left == 1 else ""
        messages += [{"role": "assistant", "content": completion.text},
                     {"role": "tool", "content": result}]
    return attempt


def run_structured(session: Session, model: LanguageModel, budget: Budget) -> Attempt:
    """Strategy A: one prompt with structured debug data and no debugger."""
    single = replace(budget, max_tool_calls=0)
    return converse(session, model, structured_prompt(session), None, single)


def run_debugger(session: Session, model: LanguageModel, budget: Budget) -> Attempt:
    """Strategy B: the model starts from the signal and the raw trace and queries GDB."""
    trace = "\n".join(session.trace[-TRACE_TAIL:])
    prompt = (
        f"The firmware stopped with {session.signal}. The core is open in GDB at frame 0.\n"
        f"Raw trace, oldest first:\n{trace}\n\nUse the gdb tool, then give the JSON answer."
    )
    return converse(session, model, prompt, [{"type": "function", "function": GDB_TOOL}], budget)


def run_baseline(session: Session) -> Attempt:
    """Strategy C: fixed rules on the signal, the first firmware frame and the last events."""
    frames = session.firmware_frames()
    if not frames:
        return Attempt().settle(unknown_answer())
    fault_class = "null_pointer" if session.signal == "SIGSEGV" else "out_of_bounds_write"
    if session.signal == "SIGABRT":
        events = [row.split()[1] for row in session.trace[-2:]]
        fault_class = next(
            (BASELINE_RULES[e] for e in reversed(events) if e in BASELINE_RULES), fault_class
        )
    name, line = frames[0].function, frames[0].line or 0
    return Attempt().settle(Answer(function=name, line=line, fault_class=fault_class))
