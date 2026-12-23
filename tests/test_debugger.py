"""Output parsing and the command allowlist, checked against hand-written expectations."""

import pytest

from harness.debugger import (
    CommandRejected, Frame, Session, check_command, parse_backtrace, parse_symbols, parse_variables,
)

BACKTRACE = """\
#0  __pthread_kill_implementation (signo=6, threadid=<optimized out>) at ./nptl/pthread_kill.c:44
#1  0x00007ffff7c3b507 in __assert_fail () from /lib/x86_64-linux-gnu/libc.so.6
#2  0x0000555555555a10 in SensorHub::send (this=0x7ffe0b0, report=0x7ffe110) at sensor.cpp:119
#3  0x0000555555555399 in main () at sensor.cpp:145
"""
FORBIDDEN = [
    "shell ls", "!ls", "python print(1)", "pipe bt | cat", "| bt | cat", "call reset()",
    "print reset()", "print count = 0", "print count++", "set var count = 0", "set logging on",
    "run", "attach 1", "kill", "source commands.gdb", "generate-core-file other",
    "dump memory out.bin 0 10", "restore out.bin", "file /bin/sh", 'print $_shell("ls")',
    "print $pc", "x/65xw 0x1000", "x/0xw 0x1000", "x/4i main", "list 1,400",
    "backtrace\nshell ls", "bt; shell ls", "define hook", "print *(int *) 0", "",
]
PERMITTED = [
    "backtrace", "bt 5", "frame 3", "info locals", "info args", "print *unit",
    "p unit->programme->steps[0].seconds", "print/x link.pool[index]", "x/16xw 0x7fffffffe0b0",
    "x/64xb &unit->history", "list", "list 40", "list tick", "list SensorHub::push",
]


def test_backtrace_is_parsed() -> None:
    frames = parse_backtrace("Loading symbols\n" + BACKTRACE)
    assert [frame.number for frame in frames] == [0, 1, 2, 3]
    assert frames[1] == Frame(1, "__assert_fail", "", None, None)
    session = Session("sensor.cpp", "", "SIGABRT", [], {"0|backtrace": BACKTRACE})
    assert session.firmware_frames() == [
        Frame(2, "SensorHub::send", "this=0x7ffe0b0, report=0x7ffe110", "sensor.cpp", 119),
        Frame(3, "main", "", "sensor.cpp", 145),
    ]


def test_variables_and_symbols_are_parsed() -> None:
    text = "frame = 0x0\nunit = {mode = 1, id = 2}\nNo more."
    assert parse_variables(text) == {"frame": "0x0", "unit": "{mode = 1, id = 2}"}
    text = "File a.c:\n3:\tint a(void);\n\nFile b.c:\n70:\tvoid c(int *);\n9:\tint b(void);\n"
    assert parse_symbols(text, "b.c") == [(9, "int b(void)"), (70, "void c(int *)")]


@pytest.mark.parametrize("command", FORBIDDEN)
def test_forbidden_commands_are_rejected(command: str) -> None:
    with pytest.raises(CommandRejected):
        check_command(command)


@pytest.mark.parametrize("command", PERMITTED)
def test_read_only_commands_are_permitted(command: str) -> None:
    assert check_command(f"  {command} ") == command
