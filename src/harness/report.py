"""Writes the JSON results, the Markdown report and the figure."""

import json
from pathlib import Path
from typing import Any

from matplotlib.figure import Figure

from harness.grading import COSTS, GRADES, OUTCOMES, STRATEGIES


def _interval(value: dict[str, float]) -> str:
    return f"{value['mean']:.2f} [{value['low']:.2f}, {value['high']:.2f}]"


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    return [f"| {' | '.join(row)} |" for row in (header, ["---"] * len(header), *rows)]


def recommendation(paired: dict[str, Any]) -> str:
    """Derive the recommendation from the paired location result and the token cost."""
    location, tokens = paired["location_correct"], paired["evaluated_tokens"]["mean"]
    if location["p_value"] < 0.05:
        better = "structured data" if location["mean"] > 0 else "debugger access"
        return f"The paired test on fault location favours {better}."
    cheaper = "structured data" if tokens < 0 else "debugger access"
    return (
        "No difference in fault location was established. On cost alone, "
        f"{cheaper} evaluates fewer or equally many tokens per case."
    )


def render_markdown(results: dict[str, Any]) -> str:
    """Render the report."""
    meta, summary = results["environment"], results["summary"]
    paired = summary["structured_minus_debugger"]
    rows = [
        [name, *(_interval(row[key]) for key in GRADES), *(f"{row[key]:.2f}" for key in COSTS),
         *(str(row[key]) for key in OUTCOMES)]
        for name, row in summary["strategies"].items()
    ]
    differences = [[key, _interval(v), f"{v['p_value']:.3f}"] for key, v in paired.items()]
    scripted = "The model is a script, so this report does not describe a language model."
    complete = meta["mode"] == "full" and meta["cases_completed"] == meta["cases_planned"]
    advice = recommendation(paired) if complete else (
        "No recommendation is given, because it needs a full run that completes every case."
    )
    return "\n".join([
        "# Evaluation report", "",
        f"Mode: {meta['mode']}. Model: {meta['model']}. Processor: {meta['processor']}.",
        f"Cases completed: {meta['cases_completed']} of {meta['cases_planned']}.",
        *([scripted] if meta["mode"] == "replay" else []), "",
        *_table(["strategy", *GRADES, *COSTS, *OUTCOMES], rows), "",
        "Success rates have 95 percent Wilson intervals. Costs are means per case. The last "
        f"{len(OUTCOMES)} columns are counts.", "",
        "The baseline rules were written by the author of the cases and are not blind. Its scores "
        "do not show that rules work better than a model on unseen faults.", "",
        "## Structured data minus debugger access, paired by case", "",
        *_table(["measure", "mean difference, 95 percent bootstrap interval", "sign test p"],
                differences), "",
        "## Recommendation", "", advice, "",
        f"With {meta['cases_completed']} cases only large differences can be seen.", "",
    ])


def draw_figure(strategies: dict[str, Any], path: Path) -> None:
    """Draw success rates with intervals next to token cost and latency."""
    figure = Figure(figsize=(11, 3.6), layout="constrained")
    rates, *costs = figure.subplots(1, 3)
    for shift, key, label, colour in (
        (-0.19, "location_correct", "Fault location", "#2f5d8a"),
        (0.19, "class_correct", "Fault class", "#c98a2b"),
    ):
        for index, name in enumerate(STRATEGIES):
            value = strategies[name][key]
            errors = [[max(0.0, value["mean"] - value["low"])],
                      [max(0.0, value["high"] - value["mean"])]]
            rates.bar(index + shift, value["mean"], 0.36, yerr=errors, capsize=3, color=colour,
                      label=label if index == 0 else "_nolegend_")
    rates.set(ylim=(0, 1), title="Success rate, 95 percent interval")
    rates.set_xticks(range(len(STRATEGIES)), STRATEGIES)
    rates.legend(frameon=False)
    titles = {"input_tokens": "Mean input tokens per case", "latency_s": "Mean latency (s)"}
    for axis, (key, title) in zip(costs, titles.items(), strict=True):
        axis.bar(STRATEGIES, [strategies[name][key] for name in STRATEGIES], color="#7a8b99")
        axis.set(title=title)
    figure.savefig(path, dpi=150)


def write_results(results: dict[str, Any], directory: Path) -> None:
    """Write results.json, report.md and comparison.png."""
    directory.mkdir(parents=True, exist_ok=True)
    text = json.dumps(results, indent=2) + "\n"
    (directory / "results.json").write_text(text, encoding="utf-8")
    (directory / "report.md").write_text(render_markdown(results), encoding="utf-8")
    draw_figure(results["summary"]["strategies"], directory / "comparison.png")
