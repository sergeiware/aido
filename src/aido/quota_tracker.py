"""Per-family CLI quota tracker for Gemini models.

Tracks quota saturation per model family (3x, 2.5) with progressive cooldown.
Both research_config.py and research_config_x.py import the singleton.

Thread-safe — nodes can run in parallel (fan-out in research graphs).
"""

from __future__ import annotations

import threading
import time


class CLIQuotaTracker:
    """Tracks Gemini CLI quota exhaustion per model family with progressive cooldown.

    Families are arbitrary strings (typically "3x" and "2.5") that group
    models sharing the same quota pool. Each family has independent
    cooldown state and progressive backoff.
    """

    _BASE_COOLDOWN_S = 120
    _MAX_COOLDOWN_S = 900

    def __init__(self) -> None:
        self._lock = threading.Lock()
        # Per-family: {family: {"exhausted_until": float, "hits": int}}
        self._families: dict[str, dict[str, float | int]] = {}

    def _get_family(self, family: str) -> dict[str, float | int]:
        """Get or create family state dict."""
        if family not in self._families:
            self._families[family] = {"exhausted_until": 0.0, "hits": 0}
        return self._families[family]

    def is_exhausted(self, family: str | None = None) -> bool:
        """Return True if CLI quota cooldown is active.

        If family is None, returns True if ANY family is exhausted (backward compat).
        If family is given, checks only that family.
        """
        with self._lock:
            now = time.time()
            if family is not None:
                state = self._families.get(family)
                if state is None:
                    return False
                return now < state["exhausted_until"]
            # No family specified — check all
            return any(now < s["exhausted_until"] for s in self._families.values())

    def record_quota_hit(self, family: str = "3x") -> None:
        """Record a quota error for a family — sets/extends cooldown."""
        with self._lock:
            state = self._get_family(family)
            hits = int(state["hits"])
            cooldown = min(
                self._BASE_COOLDOWN_S * (2**hits),
                self._MAX_COOLDOWN_S,
            )
            state["exhausted_until"] = time.time() + cooldown
            state["hits"] = hits + 1

    def record_success(self, family: str | None = None) -> None:
        """Record a CLI success — resets cooldown and hit counter.

        If family is None, resets ALL families (backward compat).
        """
        with self._lock:
            if family is not None:
                if family in self._families:
                    self._families[family] = {"exhausted_until": 0.0, "hits": 0}
            else:
                for f in self._families:
                    self._families[f] = {"exhausted_until": 0.0, "hits": 0}

    def remaining_cooldown(self, family: str | None = None) -> float:
        """Return seconds remaining in cooldown (0 if not exhausted).

        If family is None, returns max across all families.
        """
        with self._lock:
            now = time.time()
            if family is not None:
                state = self._families.get(family)
                if state is None:
                    return 0.0
                return max(0.0, float(state["exhausted_until"]) - now)
            if not self._families:
                return 0.0
            return max(max(0.0, float(s["exhausted_until"]) - now) for s in self._families.values())

    def pre_seed(self, family: str, exhausted: bool) -> None:
        """Pre-seed a family's state from quota API data.

        If exhausted=True, sets cooldown to MAX_COOLDOWN_S.
        If exhausted=False, clears state for that family.
        """
        with self._lock:
            if exhausted:
                self._families[family] = {
                    "exhausted_until": time.time() + self._MAX_COOLDOWN_S,
                    "hits": 0,
                }
            else:
                self._families[family] = {"exhausted_until": 0.0, "hits": 0}

    def reset(self) -> None:
        """Reset all state — for testing."""
        with self._lock:
            self._families.clear()


# Module-level singleton — shared across all nodes and graphs
cli_quota_tracker = CLIQuotaTracker()
