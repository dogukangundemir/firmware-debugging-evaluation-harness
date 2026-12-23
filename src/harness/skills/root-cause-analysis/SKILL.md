---
name: root-cause-analysis
description: Find the function and line that caused a firmware crash, not only the place where it stopped.
---
# Debugging guide

1. Read the signal. SIGSEGV means a bad address was used. SIGABRT means an assertion failed.
2. Find the first frame that belongs to the firmware, below the library frames.
3. Name the value that is wrong at that point.
4. Ask which earlier function wrote that value. The crash is often in a different function.
5. Read the trace backwards to see which event came just before the crash.
6. Report the line that wrote the wrong value or that lacks a check.

Fault classes:
- null_pointer: a missing object is used without a check.
- out_of_bounds_write: a write lands past the end of an array.
- use_after_free: a released buffer is still used.
- stale_index: an index is kept after the table it points into has changed.
- integer_wraparound: an unsigned number passes its limit and wraps.
- invalid_state_transition: a state change is accepted from a state that must refuse it.
