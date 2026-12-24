"""Typed watchdog stalls and the stepped first-chunk deadline of a streaming request."""

from __future__ import annotations

import math
import os
from typing import Literal

FIRST_CHUNK_TIMEOUT_ENV = "HERMES_STREAM_FIRST_CHUNK_TIMEOUT"
DEFAULT_FIRST_CHUNK_TIMEOUT = 90.0

StallPhase = Literal["first_chunk", "mid_stream"]


class StreamStallTimeout(TimeoutError):
    """The stale-stream watchdog cut this attempt; ``__cause__`` is the socket error the abort produced."""

    def __init__(self, phase: StallPhase, threshold: float):
        self.phase, self.threshold = phase, threshold
        super().__init__(
            f"no first chunk within {threshold:.0f}s" if phase == "first_chunk"
            else f"stream stalled for {threshold:.0f}s")


def is_first_chunk_stall(error: object) -> bool:
    return isinstance(error, StreamStallTimeout) and error.phase == "first_chunk"


def first_chunk_timeout_steps() -> list[float]:
    """HERMES_STREAM_FIRST_CHUNK_TIMEOUT as seconds per step (``"180"`` or ``"180,240"``).
    One empty, non-numeric or non-positive item voids the whole value."""
    try:
        steps = [float(item) for item in os.environ.get(FIRST_CHUNK_TIMEOUT_ENV, "").split(",")]
    except ValueError:
        return [DEFAULT_FIRST_CHUNK_TIMEOUT]
    return steps if all(math.isfinite(s) and s > 0 for s in steps) else [DEFAULT_FIRST_CHUNK_TIMEOUT]


def current_first_chunk_step(agent) -> float:
    """The step for this attempt: one further per first-chunk stall of the same API call, then the last."""
    steps = first_chunk_timeout_steps()
    return steps[min(getattr(agent, "_first_chunk_timeouts", 0), len(steps) - 1)]
