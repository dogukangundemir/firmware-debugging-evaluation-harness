# Firmware Debugging Evaluation Harness

When firmware crashes, does a small language model find the cause more often if it gets
one prepared summary of the crash, or if it can ask GDB its own questions? And how many
tokens and seconds does each way take? This project tests both on small synthetic
firmware programs with real core dumps, GDB and a model that runs locally.

## Status

No comparison result is available yet: the study is implemented and tested, but it has
not been run in full. `python run.py` will write the results to `results/`.

## How it works

1. **Cases.** Three programs (appliance timer in C, sensor event queue in C++, link
   state machine in C) have four faults each. A numeric flag selects the fault and is
   resolved before compilation, so neither the source nor the symbols show it.
2. **Capture.** Each program runs under GDB until it crashes. GDB saves the core, and
   the program leaves a short event trace.
3. **Strategies.** All three answer with function, line and fault class, or "unknown".
4. **Grading.** The location is correct if the function matches and the line is within
   three lines. The fault class is graded separately.

| Strategy | What it receives |
|---|---|
| Structured | One prompt: parsed backtrace, variables, function list, trace tail, source |
| Debugger | Signal and trace tail, then at most five read-only GDB calls in JSON |
| Baseline | No model: fixed rules on signal, first firmware frame and last events |

Both model strategies share one answer format and one debugging guide, stored as an
agent skill in `src/harness/skills/`. The report gives Wilson intervals, paired
differences with bootstrap intervals, an exact sign test, tokens, latency, calls,
invalid calls and abstentions. The model is local, so cost is given in tokens.

**Safety.** The model can only use an allowlist: backtrace, frame, locals, arguments,
plain variables, bounded memory reads and source listing. Everything else is rejected.
GDB opens the saved core, never a running process, when it answers the model.

## How to reproduce

Python 3.12, gcc, g++ and gdb are needed. The study runs on the CPU only.

```
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
hf download Qwen/Qwen2.5-Coder-0.5B-Instruct \
  --revision ea3f2471cf1b1f0db85067f1ef93848e38e88c25 \
  --local-dir assets/Qwen--Qwen2.5-Coder-0.5B-Instruct
pytest
python run.py
```

- `python -m harness run` is the same as `python run.py`.
- `--smoke` evaluates two cases with the real model.
- Both save the GDB output of their cases to `recordings/`. `--replay` then uses these
  files and a scripted model, without gcc, gdb or a language model.

Decoding is greedy. No new case starts after 13 minutes, and the report states how many
cases were completed. It gives a recommendation only after a full run of all cases.
The processor name, tool versions and Git commit are saved with the results. Commit
before a full run: the commit is marked `-dirty` if tracked files have changed.

## Limits

- Twelve cases show only large differences. The sign test needs at least six
  differing cases to fall below 0.05; with exactly six, all must point the same way.
- The programs are synthetic and run on the host computer. Firmware on a real device
  may fail in other ways.
- One small model is tested. A larger model may use a debugger differently.
- The structured prompt holds the full source file, while the debugger strategy must
  ask for source lines. The comparison covers the whole setup, not the format alone.
- The baseline rules were written by the author of the cases, so they are not blind.
- Released buffers come from fixed pools with a tag check, not from the heap, so that
  every crash is repeatable.
