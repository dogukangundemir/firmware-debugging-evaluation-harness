"""Reply parsing, budgets, abstention, grading and statistics."""

import json
import math
from dataclasses import replace

import pytest

from harness.corpus import Truth
from harness.debugger import Session, parse_backtrace
from harness.grading import COSTS, STRATEGIES, grade, paired_difference, proportion, summarise
from harness.model import Budget, Completion, PromptTooLong
from harness.report import render_markdown
from harness.strategies import (
    Answer, ToolCall, clip, parse_reply, run_baseline, run_debugger, run_structured,
)

ANSWER = '{"function": "tick", "line": 12, "fault_class": "Null pointer"}'
UNKNOWN = '{"function": "unknown", "line": 0, "fault_class": "unknown"}'
SESSION = Session("timer.c", "int main(void);\n", "SIGSEGV", ["000 load 1"], {
    "0|backtrace": "#0  0x01 in tick (unit=0x0) at timer.c:12\n#1  main () at timer.c:30",
    "0|frame 1": "#1  main () at timer.c:30",
    "1|info locals": "count = 4",
})


def call(command: str) -> str:
    body = json.dumps({"name": "gdb", "arguments": {"command": command}})
    return f"<tool_call>\n{body}\n</tool_call>"


class FixedModel:
    """Returns prepared replies, repeats the last one and keeps every prompt."""

    name = "fixed"

    def __init__(self, *replies: str) -> None:
        self.replies, self.prompts = replies, []

    def complete(self, messages, tools, budget) -> Completion:
        if budget.max_input_tokens < 100:
            raise PromptTooLong
        self.prompts.append(list(messages))
        return Completion(self.replies[min(len(self.prompts), len(self.replies)) - 1], 100, 40, 7)


def test_replies_are_parsed() -> None:
    expected = Answer(function="tick", line=12, fault_class="null_pointer")
    assert parse_reply(f"The cause is:\n```json\n{ANSWER}\n```") == expected
    assert parse_reply(call("bt")) == ToolCall(name="gdb", arguments={"command": "bt"})
    for broken in (
        "", "no object", '{"function": "tick"', ANSWER.replace("12", "-1"),
        ANSWER.replace("Null", "Other"), call("bt").replace("gdb", "shell"),
        '{"name": "gdb", "arguments": "bt"}',
    ):
        assert parse_reply(broken) is None, broken


def test_abstention_is_separate_from_an_invalid_reply() -> None:
    abstained = run_structured(SESSION, FixedModel(UNKNOWN), Budget())
    invalid = run_structured(SESSION, FixedModel("I am not sure."), Budget())
    assert (abstained.outcome, invalid.outcome) == ("abstained", "no_valid_answer")
    assert abstained.answer == invalid.answer == parse_reply(UNKNOWN)


def test_budgets_are_enforced() -> None:
    model = FixedModel(call("backtrace"))
    attempt = run_debugger(SESSION, model, Budget())
    assert (attempt.tool_calls, len(model.prompts), attempt.outcome) == (5, 6, "no_valid_answer")
    assert (attempt.input_tokens, attempt.evaluated_tokens, attempt.output_tokens) == (600, 240, 42)
    assert "No debugger calls are left" in model.prompts[-1][-1]["content"]
    for strategy in (run_structured, run_debugger):
        attempt = strategy(SESSION, FixedModel(ANSWER), Budget(max_input_tokens=5))
        assert attempt.outcome == "over_budget"


def test_debugger_strategy_keeps_the_frame_and_counts_invalid_calls() -> None:
    model = FixedModel(call("frame 1"), call("info locals"), call("shell ls"), "text", ANSWER)
    attempt = run_debugger(SESSION, model, Budget())
    results = [m["content"] for m in model.prompts[-1] if m["role"] == "tool"]
    assert results[1] == "count = 4" and results[2].startswith("Rejected")
    assert (attempt.tool_calls, attempt.invalid_calls, attempt.outcome) == (3, 2, "answered")


def test_baseline_uses_signal_and_first_frame() -> None:
    assert run_baseline(SESSION).answer == parse_reply(ANSWER)


@pytest.mark.parametrize(("trace", "fault_class"), [
    (["000 clear 2", "001 load 1"], "stale_index"),
    (["000 clear 2", "001 send 1"], "use_after_free"),
    (["000 clear 2", "001 load 1", "002 load 1"], "out_of_bounds_write"),
])
def test_baseline_uses_the_last_two_events_after_an_abort(trace, fault_class) -> None:
    session = replace(SESSION, signal="SIGABRT", trace=trace)
    assert run_baseline(session).answer.fault_class == fault_class


def test_long_output_is_marked_and_keeps_the_firmware_frames() -> None:
    library = [f"#{n}  0x01 in __library_{n} (value={'9' * 150}) at ./abort.c:{n}"
               for n in range(9)]
    firmware = ["#9  0x02 in verify (unit=0x1) at timer.c:12", "#10 0x03 in main () at timer.c:30"]
    clipped = clip("\n".join([*library, *firmware]))
    assert "\n[truncated]\n" in clipped and len(clipped) < 1250
    assert [frame.function for frame in parse_backtrace(clipped)][-2:] == ["verify", "main"]
    assert clip("count = 4") == "count = 4"


@pytest.mark.parametrize(("mode", "completed", "expected"), [
    ("full", 12, "favours structured data"),
    ("full", 11, "No recommendation is given"),
    ("smoke", 12, "No recommendation is given"),
])
def test_recommendation_needs_a_complete_full_run(mode, completed, expected) -> None:
    records = [
        dict.fromkeys(COSTS, 1.0) | {
            "strategy": name, "outcome": "answered", "class_correct": False,
            "location_correct": name == "structured",
        }
        for _ in range(completed) for name in STRATEGIES
    ]
    environment = {"mode": mode, "model": "fixed", "processor": "none",
                   "cases_completed": completed, "cases_planned": 12}
    report = render_markdown({"environment": environment, "summary": summarise(records)})
    assert expected in report and "are not blind" in report


@pytest.mark.parametrize(("function", "line", "fault_class", "location", "same_class"), [
    ("push", 50, "stale_index", True, True),
    ("SensorHub::push(int)", 53, "null_pointer", True, False),
    ("push", 54, "stale_index", False, True),
    ("push_batch", 50, "stale_index", False, True),
    ("unknown", 0, "unknown", False, False),
])
def test_grading(function, line, fault_class, location, same_class) -> None:
    truth = Truth("push", 50, "stale_index", "SIGABRT", "verify")
    answer = Answer(function=function, line=line, fault_class=fault_class)
    assert grade(answer, truth) == {"location_correct": location, "class_correct": same_class}


def test_statistics_match_closed_forms() -> None:
    z, n, p = 1.959963984540054, 12, 5 / 12
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    wilson = proportion(5, 12)
    assert (wilson["low"], wilson["high"]) == pytest.approx((centre - half, centre + half))
    paired = paired_difference([1] * 6 + [0] * 6, [0] * 12)
    assert (paired["mean"], paired["p_value"]) == pytest.approx((0.5, 2 * 0.5**6))
    assert 0 < paired["low"] < 0.5 < paired["high"] < 1
    assert paired_difference([1, 0], [1, 0])["p_value"] == 1.0
