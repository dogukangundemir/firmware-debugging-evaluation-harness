"""Grading against the ground truth, and statistics over paired cases."""

from typing import Any

import numpy as np
from scipy.stats import binomtest

from harness.corpus import Truth
from harness.strategies import Answer

STRATEGIES = ("structured", "debugger", "baseline")
LINE_TOLERANCE = 3
GRADES = ("location_correct", "class_correct")
TOKENS = ("input_tokens", "evaluated_tokens", "output_tokens")
COSTS = (*TOKENS, "latency_s", "tool_calls", "invalid_calls")
OUTCOMES = ("abstained", "no_valid_answer", "over_budget")


def plain_name(function: str) -> str:
    """Drop the arguments and the class qualifier of a function name."""
    return function.split("(")[0].split("::")[-1].strip()


def grade(answer: Answer, truth: Truth) -> dict[str, bool]:
    """Grade the location and the fault class separately."""
    close = abs(answer.line - truth.line) <= LINE_TOLERANCE
    return {
        "location_correct": close and plain_name(answer.function) == truth.function,
        "class_correct": answer.fault_class == truth.fault_class,
    }


def proportion(successes: int, total: int) -> dict[str, float]:
    """Return a success rate with its 95 percent Wilson interval."""
    interval = binomtest(successes, total).proportion_ci(0.95, method="wilson")
    return {"mean": successes / total, "low": float(interval.low), "high": float(interval.high)}


def paired_difference(first: list[float], second: list[float]) -> dict[str, float]:
    """Return the mean paired difference, a bootstrap interval and an exact sign test."""
    differences = np.subtract(np.asarray(first, float), np.asarray(second, float))
    samples = np.random.default_rng(0).choice(differences, size=(10_000, len(differences)))
    low, high = np.percentile(samples.mean(axis=1), [2.5, 97.5])
    wins, changed = int((differences > 0).sum()), int((differences != 0).sum())
    p_value = float(binomtest(wins, changed).pvalue) if changed else 1.0
    mean = float(differences.mean())
    return {"mean": mean, "low": float(low), "high": float(high), "p_value": p_value}


def summarise(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarise every strategy and compare structured data with debugger access."""
    columns = {
        name: {key: [r[key] for r in records if r["strategy"] == name]
               for key in (*GRADES, *COSTS, "outcome")}
        for name in STRATEGIES
    }
    strategies = {
        name: {key: proportion(sum(column[key]), len(column[key])) for key in GRADES}
        | {key: float(np.mean(column[key])) for key in COSTS}
        | {key: column["outcome"].count(key) for key in OUTCOMES}
        for name, column in columns.items()
    }
    paired = {
        key: paired_difference(columns["structured"][key], columns["debugger"][key])
        for key in (*GRADES, "input_tokens", "evaluated_tokens", "latency_s")
    }
    return {"strategies": strategies, "structured_minus_debugger": paired}
