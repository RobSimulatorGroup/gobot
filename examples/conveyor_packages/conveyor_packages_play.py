"""Editor Play controller for the Newton VBD conveyor workcell."""

from __future__ import annotations

import os

import gobot
from gobot.render import clear_debug_arrows


class Script(gobot.NodeScript):
    """Drive the Newton rigid/deformable package runtime during Play."""

    def _ready(self) -> None:
        self._newton_play = None
        backend = os.environ.get("GOBOT_CONVEYOR_BACKEND", "newton").strip().lower()
        if backend != "newton":
            raise ValueError(
                f"GOBOT_CONVEYOR_BACKEND={backend!r} is unsupported; only 'newton' is supported"
            )
        from conveyor_newton_runtime import NewtonConveyorPlay

        self._newton_play = NewtonConveyorPlay(self)
        self._newton_play.start()

    def _physics_process(self, delta: float) -> None:
        del delta

    def _process(self, delta: float) -> None:
        del delta
        if self._newton_play is not None:
            self._newton_play.process()

    def _exit_tree(self) -> None:
        if self._newton_play is not None:
            self._newton_play.close()
        clear_debug_arrows()
        if self.context is not None and self.context.has_world:
            try:
                self.context.clear_external_forces()
            except Exception:
                pass
