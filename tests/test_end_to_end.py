"""The whole path: programs, cores, recordings, replay, decoder and the real model."""

import json
import re
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from harness.__main__ import main, record_case, run_study
from harness.corpus import (
    ALL_CASES, CASE_DIR, SOURCES, Case, build, load_truth, render_source, run_tool,
)
from harness.debugger import Session, parse_backtrace
from harness.grading import COSTS, GRADES, STRATEGIES, plain_name
from harness.model import MODEL_DIR, Budget, CachedDecoder, LocalModel, ScriptedModel
from harness.strategies import (
    FAULT_CLASSES, clip, run_debugger, run_structured, system_message,
)

MODEL_PATH = Path(__file__).parents[1] / MODEL_DIR
needs_toolchain = pytest.mark.skipif(
    not all(shutil.which(tool) for tool in ("gcc", "g++", "gdb")), reason="needs gcc, g++ and gdb"
)
needs_model = pytest.mark.skipif(
    not (MODEL_PATH / "model.safetensors").is_file(), reason="needs the downloaded model"
)
# Hand-written in the format of GDB, so that replay is testable without a toolchain.
HAND_WRITTEN = Session("timer.c", "int main(void);\n", "SIGSEGV", ["000 load 9"], {
    "0|backtrace": "#0  0x01 in enter_step (unit=0x7ff0) at timer.c:58\n#1  main () at timer.c:140",
    "0|info args": "unit = 0x7ff0",
    "0|print *unit": "$1 = {mode = MODE_RUNNING, programme = 0x0}",
})


@pytest.fixture(scope="session")
def recorded(tmp_path_factory: pytest.TempPathFactory) -> list[Path]:
    """Record all cases twice in separate folders."""
    folders = [tmp_path_factory.mktemp("first"), tmp_path_factory.mktemp("second")]
    with ThreadPoolExecutor(6) as pool:
        jobs = [pool.submit(record_case, case, folder / "build", folder)
                for folder in folders for case in ALL_CASES]
        for job in jobs:
            job.result()
    return folders


def load(folder: Path, case: Case) -> Session:
    return Session.load(folder / f"{case.case_id}.json")


@needs_toolchain
@pytest.mark.parametrize("program", SOURCES)
def test_sources_match_the_preprocessor_and_run_cleanly(program: str, tmp_path: Path) -> None:
    original = CASE_DIR / SOURCES[program]
    for flag in range(5):
        rendered = tmp_path / original.name
        rendered.write_text(render_source(Case(program, flag)), encoding="utf-8")
        assert "FAULT" not in rendered.read_text(encoding="utf-8")
        options = ["-E", "-P", "-DNDEBUG", f"-DFAULT={flag}"]
        compiler = "g++" if original.suffix == ".cpp" else "gcc"
        expected, actual = (
            run_tool([compiler, *options, str(path)], tmp_path) for path in (original, rendered)
        )
        assert expected.returncode == 0 and expected.stdout.split() == actual.stdout.split()
    result = run_tool([str(build(Case(program, 0), tmp_path))], tmp_path)
    assert (result.returncode, result.stderr) == (0, "")


@needs_toolchain
def test_cores_match_the_ground_truth_and_a_second_build(recorded: list[Path]) -> None:
    truths = {case: load_truth(case) for case in ALL_CASES}
    assert len(truths) == 12
    assert {truth.fault_class for truth in truths.values()} == set(FAULT_CLASSES)
    assert sum(truth.function != truth.crash_function for truth in truths.values()) >= 6
    for case, truth in truths.items():
        first, second = (load(folder, case) for folder in recorded)
        frames, again = ([(f.function, f.line) for f in session.firmware_frames()]
                         for session in (first, second))
        assert first.signal == second.signal == truth.signal, case
        assert plain_name(frames[0][0]) == truth.crash_function, case
        assert frames == again and first.trace == second.trace, case
        shown = parse_backtrace(clip(first.query("backtrace")))
        assert [(f.function, f.line) for f in shown][-len(frames):] == frames, case
        starts = [text for line, text in first.symbols() if line <= truth.line]
        assert re.search(r"(\w+)\(", starts[-1])[1] == truth.function, case


class KeepingModel(ScriptedModel):
    """Scripted model that keeps the prompts it receives."""

    def __init__(self) -> None:
        self.prompts: list[list[dict[str, str]]] = []

    def complete(self, messages, tools, budget):
        self.prompts.append(list(messages))
        return super().complete(messages, tools, budget)


@needs_toolchain
def test_prompts_do_not_contain_labels_or_flags(recorded: list[Path]) -> None:
    for case in ALL_CASES:
        model, session = KeepingModel(), load(recorded[0], case)
        run_structured(session, model, Budget())
        run_debugger(session, model, Budget())
        assert len(model.prompts) == 4
        for prompt in model.prompts:
            assert prompt[0] == system_message()
            evidence = "\n".join(m["content"] for m in prompt[1:] if m["role"] != "assistant")
            for hidden in (*FAULT_CLASSES, case.case_id, "FAULT", "crash_function"):
                assert hidden not in evidence, (case, hidden)


def replay(recordings: Path, output: Path) -> dict:
    options = ["run", "--replay", "--recordings", str(recordings), "--output", str(output)]
    assert main(options) == 0
    assert (output / "replay/comparison.png").read_bytes().startswith(b"\x89PNG")
    assert "does not describe a language model" in (output / "replay/report.md").read_text()
    results = json.loads((output / "replay/results.json").read_text(encoding="utf-8"))
    for record in results["cases"]:
        del record["latency_s"]
    return results


def test_replay_is_repeatable_without_tools(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    HAND_WRITTEN.save(tmp_path / "timer-1.json")
    monkeypatch.setenv("PATH", "")
    first, second = (replay(tmp_path, tmp_path / name) for name in ("a", "b"))
    assert first["cases"] == second["cases"]
    assert first["environment"]["gdb"] == "unavailable"
    answers = {(r["answer"]["function"], r["answer"]["line"]) for r in first["cases"]}
    assert answers == {("enter_step", 58)}


@needs_toolchain
def test_replay_of_all_recorded_cases(recorded: list[Path], tmp_path: Path) -> None:
    results = replay(recorded[0], tmp_path)
    assert results["environment"]["cases_completed"] == 12 and len(results["cases"]) == 36
    assert "With 12 cases only large differences" in (tmp_path / "replay/report.md").read_text()


@needs_toolchain
def test_smoke_command_runs_two_cases(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("harness.__main__.LocalModel", lambda directory: ScriptedModel())
    folders = [part for name in ("output", "recordings", "build")
               for part in (f"--{name}", str(tmp_path / name))]
    assert main(["run", "--smoke", *folders]) == 0
    results = json.loads((tmp_path / "output/smoke/results.json").read_text(encoding="utf-8"))
    assert {record["case"] for record in results["cases"]} == {"timer-1", "sensor-1"}
    assert len(list((tmp_path / "recordings").glob("*.json"))) == 2


def test_cached_decoder_matches_library_generation() -> None:
    import torch
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(0)
    model = Qwen2ForCausalLM(Qwen2Config(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, bos_token_id=None, eos_token_id=None,
    )).double().eval()

    def reference(prompt: list[int]) -> list[int]:
        ids = torch.tensor([prompt])
        mask = torch.ones_like(ids)
        output = model.generate(ids, attention_mask=mask, max_new_tokens=8, do_sample=False)
        return output[0, len(prompt):].tolist()

    decoder = CachedDecoder(model, set())
    first = [5, 9, 2, 33, 17]
    output, evaluated = decoder.generate(first, 8)
    assert (output, evaluated) == (reference(first), 5)
    second = [*first, *output, 40, 41, 42]
    assert decoder.generate(second, 8) == (reference(second), 4)
    assert decoder.generate([5, 9, 7, 7], 8) == (reference([5, 9, 7, 7]), 2)


@needs_toolchain
@needs_model
def test_real_model_records_every_metric(tmp_path: Path) -> None:
    results = run_study(
        ALL_CASES[:1], lambda case: record_case(case, tmp_path / "build", tmp_path),
        LocalModel(MODEL_PATH), Budget(max_tool_calls=1, max_new_tokens=24), tmp_path, "test",
    )
    structured, debugger, baseline = results["cases"]
    assert tuple(record["strategy"] for record in results["cases"]) == STRATEGIES
    assert all({*COSTS, *GRADES, "outcome"} <= set(record) for record in results["cases"])
    assert structured["outcome"] != "over_budget"
    assert structured["input_tokens"] > 500 and 0 < structured["output_tokens"] <= 24
    assert debugger["input_tokens"] >= debugger["evaluated_tokens"] > 0
    assert baseline["input_tokens"] == 0 and (tmp_path / "results.json").is_file()
