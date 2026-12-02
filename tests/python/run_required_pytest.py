"""Run pytest and fail if no tests pass or if required tests are skipped."""

from __future__ import annotations

from pathlib import Path
import sys
import os

import pytest


class _OutcomeCounter:
    def __init__(self) -> None:
        self.passed = 0
        self.skipped = 0
        self.failed = 0

    def pytest_collectreport(self, report: pytest.CollectReport) -> None:
        if report.skipped:
            self.skipped += 1

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        if report.when == "call" and report.passed:
            self.passed += 1
        elif report.skipped:
            self.skipped += 1
        elif report.failed:
            self.failed += 1


def run_required_pytest(argv: list[str]) -> int:
    cwd = str(Path.cwd())
    if cwd not in sys.path:
        sys.path.append(cwd)

    allow_skipped = False
    pytest_args: list[str] = []
    for arg in argv:
        if arg.startswith("--require-env="):
            gate = arg.removeprefix("--require-env=")
            if os.environ.get(gate) != "1":
                print(f"Set {gate}=1 to run this suite")
                return 77
        elif arg == "--allow-skipped":
            allow_skipped = True
        else:
            pytest_args.append(arg)

    counter = _OutcomeCounter()
    exit_code = int(pytest.main(pytest_args, plugins=[counter]))
    if exit_code != 0:
        return exit_code
    if counter.passed == 0:
        print(
            f"ERROR: expected at least one passing test, got "
            f"passed={counter.passed}, skipped={counter.skipped}, failed={counter.failed}",
            file=sys.stderr,
        )
        return 2
    if not allow_skipped and counter.skipped > 0:
        print(
            f"ERROR: unexpected skipped test(s) in required suite: "
            f"passed={counter.passed}, skipped={counter.skipped}, failed={counter.failed}",
            file=sys.stderr,
        )
        return 3
    return 0


def main(argv: list[str] | None = None) -> int:
    return run_required_pytest(list(sys.argv[1:] if argv is None else argv))


if __name__ == "__main__":
    raise SystemExit(main())
