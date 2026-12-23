"""Reproduce every result: build the cases, run the three strategies, write results/."""

import sys

from harness.__main__ import main

if __name__ == "__main__":
    raise SystemExit(main(["run", *sys.argv[1:]]))
