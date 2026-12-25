"""Analyzer sweep — run the two-tier pass over an event log (TASK-0 Phases 2+3).

Composes the deterministic (tier-1) and generative (tier-2) passes as the design
intends: tier-1 runs first and its findings are fed to tier-2 as the corroboration
anchor (a generative finding a metric corroborates may exceed advisory; otherwise it
is advisory-capped). Storage-agnostic — operates on a list of event dicts, so a
caller loads the log (``deterministic.load_events``) and hands it in.

The raw :class:`Finding` list this returns is what the Phase-5 recommendation system
clusters into human-facing recommendations. Tier-2 is optional: with no analyst, the
sweep is the deterministic pass alone.
"""

from __future__ import annotations

from aido.analyzer import deterministic as det
from aido.analyzer import generative as gen


def run_sweep(
    events: list[dict],
    analyst: gen.Analyst | None = None,
    *,
    analysts: tuple[gen.Analyst, ...] | None = None,
    judge_call_cap: int = 1,
    config: det.Tier1Config | None = None,
) -> list[det.Finding]:
    """Run tier-1 (always) then tier-2 (if an analyst is given); return all findings.

    Tier-1 findings corroborate tier-2, so they are computed first and passed in. An
    empty event log yields no findings from either tier (never a zero-valued finding).
    """
    tier1 = det.run_tier1(events, config)
    if analyst is not None and analysts is not None:
        raise ValueError("provide analyst or analysts, not both")
    if analysts is not None:
        return tier1 + gen.run_tier2_judges(
            events,
            analysts,
            judge_call_cap=judge_call_cap,
            tier1_findings=tier1,
        )
    if analyst is None:
        return tier1
    tier2 = gen.run_tier2(events, analyst, tier1_findings=tier1)
    return tier1 + tier2
