"""Checkpoint-safe timing. Monotonic intervals never include time between invocations."""
from __future__ import annotations

import time


class RunTiming:
    def __init__(self, monotonic=time.perf_counter, calendar=time.time):
        self.monotonic = monotonic
        self.calendar = calendar
        self.session_start = monotonic()
        self.origin = calendar()
        self.prior_active = 0.0
        self.active_history_complete = True

    def restore(self, payload):
        state = payload.get("timing_state")
        if state:
            self.origin = state["calendar_origin_unix_sec"]
            self.prior_active = state["active_execution_sec"]
            self.active_history_complete = state["active_history_complete"]
        else:
            # Legacy checkpoints recorded training epochs only. Do not invent setup/I/O time.
            self.active_history_complete = False
            self.origin = None

    def snapshot(self, cumulative_training_sec):
        return {
            "timing_schema_version": 1,
            "cumulative_training_sec": float(cumulative_training_sec),
            "active_execution_sec": self.prior_active + self.monotonic() - self.session_start,
            "active_history_complete": self.active_history_complete,
            "calendar_origin_unix_sec": self.origin,
            "calendar_elapsed_sec": None if self.origin is None else self.calendar() - self.origin,
        }
