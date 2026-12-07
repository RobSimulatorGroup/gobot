"""Run the Newton VBD conveyor workcell without the editor."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable

from conveyor_config import HERE, SCENE_NAME


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run a dual-arm Sharpa or legacy LEAP sorting workcell with "
            "rigid/thin-shell/volumetric packages using Newton VBD."
        )
    )
    parser.add_argument("--scene", type=Path, default=HERE / SCENE_NAME)
    parser.add_argument("--backend", choices=("newton",), default="newton")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--substeps", type=int, default=8)
    parser.add_argument("--drop-only", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--video", type=Path)
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=640)
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--rebuild-scene", action="store_true")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--warmup-steps", type=int, default=4)
    parser.add_argument("--num-envs", type=int, default=1)
    return parser


def run(
    args: argparse.Namespace,
    *,
    tick_observer: Callable[[dict[str, Any]], bool] | None = None,
    failure_observer: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    backend = str(getattr(args, "backend", "newton")).strip().lower()
    if backend != "newton":
        raise ValueError(
            f"Unsupported conveyor backend {backend!r}; only 'newton' is supported."
        )
    if args.num_envs != 1:
        raise ValueError("Newton VBD currently supports exactly one environment")
    if args.steps is not None and args.steps <= 0:
        raise ValueError("--steps must be positive")
    if args.warmup_steps < 0:
        raise ValueError("--warmup-steps must be non-negative")
    if min(args.fps, args.width, args.height) <= 0:
        raise ValueError("video dimensions and fps must be positive")
    if args.rebuild_scene:
        from build_scene import build_scene

        args.scene = build_scene(args.scene.expanduser().resolve().parent)
    from conveyor_newton_batch import run as run_newton

    return run_newton(
        args,
        tick_observer=tick_observer,
        failure_observer=failure_observer,
    )


def main() -> None:
    args = _parser().parse_args()
    report = run(args)
    print(
        json.dumps(
            {key: value for key, value in report.items() if key != "samples"},
            indent=2,
            sort_keys=True,
        )
    )
    if report.get("failure") or (args.validate and not report.get("accepted", False)):
        raise SystemExit("Conveyor acceptance checks failed; inspect the report.")


if __name__ == "__main__":
    main()
