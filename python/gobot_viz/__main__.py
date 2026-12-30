# The gobot is a robot simulation platform.
# Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
# SPDX-License-Identifier: Apache-2.0

"""Command-line entry point for offline gobot.viz.v1 sample export."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Sequence

from .exporter import export_offline_viz_sample


def _parse_ticks(raw: str | None) -> list[int] | None:
    if raw is None or not raw.strip():
        return None
    return [int(part.strip()) for part in raw.split(",") if part.strip()]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m gobot_viz")
    sub = parser.add_subparsers(dest="command", required=True)

    exp = sub.add_parser("export-offline", help="Export a standalone offline gobot.viz.v1 sample")
    exp.add_argument("--bundle", required=True, help="Verified Scene Bundle v1 directory")
    exp.add_argument("--out", required=True, help="Output directory for offline viz sample")
    exp.add_argument("--steps", type=int, default=0, help="Number of fixed physics ticks to step")
    exp.add_argument(
        "--capture-ticks",
        default=None,
        help="Comma-separated ticks to record (0 is always captured)",
    )
    exp.add_argument("--controls", default=None, help="Optional JSON file with {'actions': [...]}")
    exp.add_argument(
        "--allow-truncated-controls",
        action="store_true",
        help="Allow control actions with tick >= steps to be skipped during truncated replay",
    )
    exp.add_argument("--allow-f32", action="store_true", help="Allow loading f32 preview bundles")
    exp.add_argument("--sample-id", default=None, help="Sample identifier")
    exp.add_argument("--title", default=None, help="Human-readable sample title")
    exp.add_argument("--description", default="", help="Human-readable sample description")

    args = parser.parse_args(argv)
    if args.command == "export-offline":
        actions = None
        if args.controls:
            payload = json.loads(Path(args.controls).read_text(encoding="utf-8"))
            actions = payload.get("actions", [])
        sample_doc = export_offline_viz_sample(
            args.bundle,
            args.out,
            allow_f32_preview=args.allow_f32,
            steps=args.steps,
            capture_ticks=_parse_ticks(args.capture_ticks),
            actions=actions,
            allow_truncated_controls=args.allow_truncated_controls,
            sample_id=args.sample_id,
            title=args.title,
            description=args.description,
        )
        print(json.dumps(sample_doc, indent=2))
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
