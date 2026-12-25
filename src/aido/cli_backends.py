"""CLI backend wrappers for Claude Code, Gemini CLI, and Gemini REST API.

These wrap the CLI tools as subprocess calls, using subscription quota
(Claude Max / Google AI Pro) instead of per-token API billing.
The Gemini REST API backend uses an API key (separate quota pool) as fallback.

Claude Code: `claude -p "prompt" --output-format json`
Gemini CLI: `gemini -p "prompt" -o json`
Gemini API: `google-genai` SDK with API key
"""

from __future__ import annotations

# pragma: no mutate start
import json
import os
import platform
import re
import subprocess
import tempfile
import threading
import time
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Self

import structlog

if TYPE_CHECKING:
    from aido.auth import AuthGrant

log = structlog.get_logger("aido.cli_backends")

# Global concurrency cap for Claude CLI subprocesses. Each `claude -p` call spawns a full
# Node.js process (~400-800 MB physical RAM, 10-20 GB virtual). Without a cap, LangGraph's
# Send fan-out during critic phases can fire 5 simultaneous subprocesses, which — combined
# with active CC sessions in iTerm — pushes observed memory to ~60 GB and freezes the
# machine. The semaphore ensures at most N subprocess slots are held concurrently across all
# callers (critics, researchers, gap analysis, etc.) regardless of LangGraph parallelism.
_MAX_CLAUDE_SUBPROCESSES = int(os.environ.get("AIDO_MAX_CLAUDE_SUBPROCESSES", "3"))
_claude_subprocess_sem = threading.Semaphore(_MAX_CLAUDE_SUBPROCESSES)


def _require_aido_project_root() -> str:
    """Return AIDO_PROJECT_ROOT or raise (TASK-0 guard).

    Subprocess calls used to fall back to cwd="." when the env var was unset,
    which under pytest meant the aido worktree itself — leaking git state
    changes (mass-staged deletions, stray commits) into the caller's repo.
    All CLI subprocess invocations must route through this helper.
    """
    root = os.environ.get("AIDO_PROJECT_ROOT")
    if not root:
        raise RuntimeError(
            "AIDO_PROJECT_ROOT is not set. Refusing to default to '.' "
            "(TASK-0 guard; silent fallback would corrupt the caller's git repo)."
        )
    return root


def _tmpdir() -> str:
    """Return a predictable temp directory. Prefers /tmp on macOS."""
    if platform.system() == "Darwin" and os.path.isdir("/tmp"):
        return "/tmp"
    return tempfile.gettempdir()


def _aido_data_dir() -> str:
    """Return the persistent aido data directory (~/.aido/ or $AIDO_HOME)."""
    return os.environ.get("AIDO_HOME") or os.path.join(os.path.expanduser("~"), ".aido")


# --- Hot config reload ---

_HOT_CONFIG_DIR = os.path.join(_aido_data_dir(), "hot-config")

# Fields that can be changed mid-run without corrupting graph state
_HOT_RELOADABLE_TIMEOUT_KEYS = frozenset(
    {
        "claude_call_s",
        "gemini_call_s",
        "compile_call_s",
        "synthesis_call_s",
        "total_run_s",
        "gap_analysis_min_remaining_s",
    }
)
_HOT_RELOADABLE_RETRY_KEYS = frozenset(
    {
        "cli_timeout_retries",
        "claude_search_prompt",
        "claude_analysis",
        "claude_compile",
        "claude_synthesis",
        "researcher",
        "synthesis",
        "craft_prompt",
        "claude_gap_analysis",
    }
)


def load_hot_config(thread_id: str) -> dict:
    """Load hot config overrides for a running thread. Returns empty dict if none.

    TASK-0 T-03: hot config is now a column on the ``aido.run_status`` row
    (was ``~/.aido/hot-config/<thread>.json``).
    """
    from aido import run_status_store

    return run_status_store.load_hot_config(thread_id)


def apply_hot_config(config: dict, overrides: dict) -> tuple[dict, list[str]]:
    """Apply hot config overrides to a research_config dict.

    Only applies allowlisted fields (timeouts, retries, synthesis caps).
    Returns (updated_config, list_of_applied_changes).
    """
    applied: list[str] = []
    for key, value in overrides.items():
        if key in _HOT_RELOADABLE_TIMEOUT_KEYS:
            config.setdefault("timeouts", {})[key] = value
            applied.append(f"timeouts.{key}={value}")
        elif key in _HOT_RELOADABLE_RETRY_KEYS:
            config.setdefault("retries", {})[key] = value
            applied.append(f"retries.{key}={value}")
        elif key == "input_cap":
            config.setdefault("synthesis", {})["input_cap"] = value
            applied.append(f"synthesis.input_cap={value}")
        elif key == "gap_analysis_input_cap":
            config.setdefault("synthesis", {})["gap_analysis_input_cap"] = value
            applied.append(f"synthesis.gap_analysis_input_cap={value}")
    return config, applied


def clear_hot_config(thread_id: str) -> bool:
    """Clear a thread's hot config. Returns True if it had a non-empty override.

    TASK-0 T-03: clears the ``hot_config`` column on the ``aido.run_status`` row.
    """
    from aido import run_status_store

    return run_status_store.clear_hot_config(thread_id)


def write_hot_config(thread_id: str, overrides: dict) -> str:
    """Write hot config overrides for a running thread. Returns a store identifier.

    TASK-0 T-03: persists to the ``hot_config`` column on the ``aido.run_status``
    row (was ``~/.aido/hot-config/<thread>.json``).
    """
    from aido import run_status_store

    return run_status_store.write_hot_config(thread_id, overrides)


# Gemini model defaults — always pass explicitly to avoid CLI default drift.
# Recovered from archived docs/orchestration/SYSTEM.md.
# Fallback chain: 3.1-pro → 3-flash → 2.5-pro → 2.5-flash → 2.5-flash-lite
GEMINI_MODEL_RESEARCH = "gemini-3.1-pro-low"
GEMINI_MODEL_CODING = "gemini-3-flash-low"

# --- Context budget constants (characters) ---
# Each CLI invocation gets a prompt. These limits keep prompts within safe bounds
# for the underlying models (~200k token context). 1 token ≈ 4 chars.
#
# Budget tiers (from largest to smallest):
#   PRIMARY   — main content the model needs to reason about (diff, report, research)
#   SECONDARY — supporting context (history, previous findings, baseline docs)
#   TERTIARY  — supplementary context (summaries, descriptions, snippets)
#   SNIPPET   — small extractions (titles, error messages, command output)

CTX_PRIMARY = 8000  # Main content: diffs, full reports, research prompts
CTX_SECONDARY = 6000  # Supporting: report baselines, merged reviews for refinement
CTX_HISTORY = 4000  # Accumulated history: loop_history, review_history
CTX_TERTIARY = 3000  # Supplementary: diff summaries, synthesis excerpts
CTX_SNIPPET = 1000  # Small: check results, error output, descriptions
CTX_TITLE = 500  # Tiny: PR titles, one-line summaries

# Max accumulated history before oldest entries are trimmed.
# Prevents unbounded growth in loop_history / review_history.
CTX_MAX_HISTORY = 12000


def trim_history(history: str, max_chars: int = CTX_MAX_HISTORY) -> str:
    """Trim accumulated history to keep within budget, preserving newest entries.

    History is formatted as sections separated by '---'. When over budget,
    drop the oldest sections first.
    """
    if len(history) <= max_chars:
        return history

    # Split on section boundaries (--- Loop N --- or --- \n\n## Loop N)
    sections = history.split("\n\n---")
    if len(sections) <= 1:
        # No sections to split — just take the tail
        return history[-max_chars:]

    # Keep newest sections that fit within budget
    result = []
    total = 0
    for section in reversed(sections):
        section_with_sep = "\n\n---" + section if result else section
        if total + len(section_with_sep) > max_chars and result:
            break
        result.append(section)
        total += len(section_with_sep)

    result.reverse()
    trimmed = "\n\n---".join(result)
    if len(sections) > len(result):
        trimmed = f"[{len(sections) - len(result)} earlier sections trimmed]\n\n---" + trimmed
    return trimmed


@dataclass
class CLIResponse:
    """Parsed response from a CLI backend."""

    content: str
    model: str
    backend: str
    success: bool
    error: str | None = None
    usage: dict | None = None  # Token counts: {input_tokens, output_tokens, ...}
    duration_ms: int | None = None  # Wall-clock time from CLI
    cost_usd: float | None = None  # Per-call cost (None on subscription plans)
    stop_reason: str | None = None  # typed CLI/SDK result subtype when available


def accumulate_usage(totals: dict, response: CLIResponse, label: str) -> dict:
    """Accumulate token usage from a CLIResponse into a totals dict.

    Args:
        totals: Running totals dict (mutated and returned).
        response: CLIResponse with optional usage data.
        label: Caller label, e.g. "claude_brief" or "gemini_pass_1".

    Returns the updated totals dict.
    """
    if not response.usage:
        return totals

    backend = response.backend
    # Initialize per-backend totals
    if backend not in totals:
        totals[backend] = {"input_tokens": 0, "output_tokens": 0, "calls": 0, "duration_ms": 0}

    u = response.usage
    totals[backend]["input_tokens"] += u.get("input_tokens", 0)
    totals[backend]["output_tokens"] += u.get("output_tokens", 0)
    totals[backend]["calls"] += 1
    if response.duration_ms:
        totals[backend]["duration_ms"] += response.duration_ms
    if response.cost_usd:
        totals[backend].setdefault("cost_usd", 0.0)
        totals[backend]["cost_usd"] += response.cost_usd

    # Per-call breakdown for detailed provenance
    totals.setdefault("calls", [])
    totals["calls"].append(
        {
            "label": label,
            "backend": backend,
            "model": response.model,
            "input_tokens": u.get("input_tokens", 0),
            "output_tokens": u.get("output_tokens", 0),
            "duration_ms": response.duration_ms,
        }
    )

    return totals


# --- Usage tracker (context-var based, auto-captures all CLI calls) ---

_active_tracker: ContextVar[UsageTracker | None] = ContextVar("_active_tracker", default=None)


@dataclass
class UsageTracker:
    """Auto-accumulates token usage from all invoke_claude/invoke_gemini calls.

    Use as a context manager around any graph run. Every CLI call made within
    the context automatically records its usage — no per-node plumbing needed.

    Usage:
        tracker = UsageTracker()
        with tracker:
            result = graph.invoke(state)
        print(tracker.summary())  # formatted usage report
    """

    totals: dict = field(default_factory=dict)

    def __enter__(self) -> Self:
        self._token = _active_tracker.set(self)
        return self

    def __exit__(self, *exc):
        _active_tracker.reset(self._token)

    def record(self, response: CLIResponse, label: str) -> None:
        """Record usage from a CLI response."""
        accumulate_usage(self.totals, response, label)

    def summary(self) -> str:
        """Format a human-readable usage summary."""
        lines = []
        total_in = 0
        total_out = 0
        total_calls = 0

        for backend_key in ("claude-code", "gemini-cli", "gemini-api"):
            bt = self.totals.get(backend_key)
            if not bt:
                continue
            label_map = {
                "claude-code": "Claude",
                "gemini-cli": "Gemini (CLI)",
                "gemini-api": "Gemini (API)",
            }
            label = label_map.get(backend_key, backend_key)
            inp = bt.get("input_tokens", 0)
            out = bt.get("output_tokens", 0)
            calls = bt.get("calls", 0)
            dur = bt.get("duration_ms", 0) / 1000
            total_in += inp
            total_out += out
            total_calls += calls

            line = f"  {label}: {inp:,} in / {out:,} out ({calls} calls, {dur:.1f}s)"
            if bt.get("cost_usd"):
                line += f" — ${bt['cost_usd']:.4f}"
            lines.append(line)

        if total_in or total_out:
            lines.append(f"  Total: {total_in:,} in / {total_out:,} out ({total_calls} calls)")

        return "\n".join(lines) if lines else "  No usage data captured"


def _record_to_active_tracker(response: CLIResponse, label: str) -> None:
    """If a UsageTracker is active, record the response."""
    tracker = _active_tracker.get()
    if tracker is not None:
        tracker.record(response, label)


# --- Monitor state (built-in graph monitoring) ---


class MonitorState:
    """Tracks graph health and emits structured monitor messages.

    Called by _stream_graph() after each node completion. Returns a list
    of status/warning strings to log. Empty list = all clear.
    """

    def __init__(self) -> None:
        self.consecutive_empty: int = 0
        self.checks_performed: int = 0

    def check(
        self,
        *,
        elapsed_s: float,
        total_timeout_s: int,
        node_name: str,
        node_elapsed_s: float,
        current_loop: int,
        max_loops: int,
        usage_tracker: UsageTracker,
        config,  # MonitoringConfig (from research_config — not imported to avoid circular dep)
        node_had_content: bool = True,
    ) -> list[str]:
        """Run monitoring checks. Returns list of messages to log."""
        from aido.quota_tracker import cli_quota_tracker

        self.checks_performed += 1
        msgs: list[str] = []

        # Time budget
        if total_timeout_s > 0:
            pct = (elapsed_s / total_timeout_s) * 100
            budget_part = f"{_format_duration(elapsed_s)} elapsed ({pct:.0f}% of budget)"
            if pct >= config.time_budget_warn_pct:
                msgs.append(f"\u26a0 {budget_part} — approaching timeout")
        else:
            budget_part = f"{_format_duration(elapsed_s)} elapsed"

        # Node stall
        if node_elapsed_s > config.node_stall_threshold_s:
            msgs.append(
                f"\u26a0 node {node_name} stalled ({node_elapsed_s:.0f}s) "
                f"— exceeds {config.node_stall_threshold_s}s threshold"
            )

        # Consecutive empty results
        if not node_had_content:
            self.consecutive_empty += 1
            if self.consecutive_empty >= config.max_consecutive_empty:
                msgs.append(f"\u26a0 {self.consecutive_empty} consecutive empty results")
        else:
            self.consecutive_empty = 0

        # Circuit breaker status
        cb_part = ""
        if cli_quota_tracker.is_exhausted():
            remaining = cli_quota_tracker.remaining_cooldown()
            cb_part = f"circuit-breaker: active ({remaining:.0f}s)"
            msgs.append(f"\u26a0 {cb_part}")
        else:
            cb_part = "circuit-breaker: inactive"

        # Burn rate
        burn_part = ""
        if config.log_burn_rate and elapsed_s > 0:
            total_out = sum(
                bt.get("output_tokens", 0)
                for bt in usage_tracker.totals.values()
                if isinstance(bt, dict)
            )
            if total_out > 0:
                rate = (total_out / elapsed_s) * 60  # tokens per minute
                burn_part = f"burn: {rate:.0f} tok/min"

        # Status line (always emitted — the primary monitor output)
        loop_part = f"loop {current_loop}/{max_loops}"
        parts = [budget_part, loop_part, cb_part]
        if burn_part:
            parts.append(burn_part)
        status_line = " | ".join(parts)
        msgs.insert(0, status_line)

        return msgs


def _format_duration(seconds: float) -> str:
    """Format seconds as human-readable duration (e.g., '3m12s')."""
    m, s = divmod(int(seconds), 60)
    if m > 0:
        return f"{m}m{s:02d}s"
    return f"{s}s"


# --- Progress tracker (context-var based, writes status file for `aido status`) ---

_STATUS_DIR = os.path.join(_aido_data_dir(), "status")

_active_progress: ContextVar[ProgressTracker | None] = ContextVar("_active_progress", default=None)


def _is_pid_alive(pid: int) -> bool:
    """Check if a process is still running.

    Uses os.kill(pid, 0) which sends no signal but checks existence and
    permission. Returns True if the process exists (including when we lack
    permission to signal it — PermissionError means the process is alive).
    """
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


@dataclass
class ProgressTracker:
    """Tracks graph execution progress and writes to a status file.

    Use as a context manager around graph runs. Nodes call progress() to
    report intra-node progress. _stream_graph calls node_done() after each node.

    The status file at ~/.aido/status/{thread_id}.json can be read by `aido status`.
    """

    graph_type: str
    thread_id: str
    query: str = ""
    plan: list[str] = field(default_factory=list)
    loop: int = 1
    max_loops: int = 1
    _start_time: float = field(default_factory=time.time)
    _completed: list[dict] = field(default_factory=list)
    _active: dict = field(default_factory=dict)  # node_name -> {phase, detail, ...}
    _usage_tracker: UsageTracker | None = None
    halt_reason: str = ""
    final_status: str = ""

    def __enter__(self) -> Self:
        self._token = _active_progress.set(self)
        self._write_status()
        return self

    def __exit__(self, exc_type, exc, tb):
        # Mark the run finished with the status the caller set through finish(), or
        # 'failed' on a raise. The row is KEPT, so `aido runs` can still list it.
        from aido import run_status_store

        if exc_type is not None:
            status = "failed"
        else:
            status = self.final_status or ("failed" if self.halt_reason else "completed")
        run_status_store.mark_completed(self.thread_id, status=status)
        _active_progress.reset(self._token)

    def progress(
        self,
        node: str,
        phase: str,
        *,
        iteration: int | None = None,
        max_iterations: int | None = None,
        detail: str = "",
    ) -> None:
        """Report intra-node progress. Called by node functions."""
        entry = {"phase": phase, "started_at": time.time()}
        if iteration is not None:
            entry["iteration"] = iteration
        if max_iterations is not None:
            entry["max_iterations"] = max_iterations
        if detail:
            entry["detail"] = detail[:200]
        self._active[node] = entry
        self._write_status()

    def node_done(self, node: str, duration_s: float, status: str = "ok") -> None:
        """Mark a node as completed. Called by _stream_graph."""
        self._completed.append(
            {
                "name": node,
                "duration_s": round(duration_s, 1),
                "status": status,
            }
        )
        self._active.pop(node, None)
        self._write_status()

    def fail(self, halt_reason: str) -> None:
        """Record that the run ended failed, so exit marks the run record ``failed``."""
        self.halt_reason = halt_reason
        self._write_status()

    def finish(self, status: str) -> None:
        """Set the status exit records: ``completed``, ``failed``, ``paused`` or ``timed_out``."""
        self.final_status = status

    def set_loop(self, loop: int) -> None:
        """Update current loop number."""
        self.loop = loop
        self._write_status()

    def to_dict(self) -> dict:
        """Serialize current state for the status file."""
        elapsed = time.time() - self._start_time
        usage_summary = {}
        if self._usage_tracker:
            usage_summary = self._usage_tracker.totals

        return {
            "graph_type": self.graph_type,
            "thread_id": self.thread_id,
            "pid": os.getpid(),
            "query": self.query[:200],
            "started_at": self._start_time,
            "elapsed_s": round(elapsed, 1),
            "loop": self.loop,
            "max_loops": self.max_loops,
            "plan": self.plan,
            "completed_nodes": self._completed,
            "active_nodes": self._active,
            "usage": usage_summary,
            **({"halt_reason": self.halt_reason} if self.halt_reason else {}),
        }

    def _write_status(self) -> None:
        """Persist the live progress payload (best-effort, non-blocking).

        TASK-0 T-03: upserts the ``aido.run_status`` row (full ``to_dict()`` in the
        ``detail`` JSONB tail + typed hot columns) instead of writing
        ``~/.aido/status/<thread>.json``.
        """
        from aido import run_status_store

        run_status_store.write_status(self.to_dict())

    def format_display(self) -> str:
        """Format a human-readable progress display."""
        elapsed = time.time() - self._start_time
        mins, secs = divmod(int(elapsed), 60)

        lines = [
            f'aido {self.graph_type} — "{self.query[:70]}..."'
            if len(self.query) > 70
            else f'aido {self.graph_type} — "{self.query}"',
            f"  Thread: {self.thread_id} | Elapsed: {mins}m {secs}s | Loop: {self.loop}/{self.max_loops}",
            "",
        ]

        # Show plan with status indicators
        if self.plan:
            lines.append("  Plan:")
            completed_names = {n["name"] for n in self._completed}
            active_names = set(self._active.keys())
            for step in self.plan:
                # A step might be "claude_research + gemini_research" (parallel)
                step_nodes = [s.strip() for s in step.split("+")]
                any_active = any(n in active_names for n in step_nodes)
                all_done = all(n in completed_names for n in step_nodes)

                if all_done:
                    # Find duration
                    dur = sum(n["duration_s"] for n in self._completed if n["name"] in step_nodes)
                    lines.append(f"    ✓ {step} ({dur:.0f}s)")
                elif any_active:
                    parts = []
                    for n in step_nodes:
                        if n in self._active:
                            a = self._active[n]
                            info = a.get("phase", "")
                            if "iteration" in a:
                                info += f" {a['iteration']}"
                                if "max_iterations" in a:
                                    info += f"/{a['max_iterations']}"
                            if a.get("detail"):
                                info += f" ({a['detail'][:50]})"
                            elapsed_node = time.time() - a.get("started_at", time.time())
                            parts.append(f"{n}: {info} [{int(elapsed_node)}s]")
                        elif n in completed_names:
                            parts.append(f"{n}: done")
                    lines.append(f"    ◉ {' | '.join(parts)}")
                else:
                    lines.append(f"    ○ {step}")
            lines.append("")

        # Usage summary
        if self._usage_tracker and self._usage_tracker.totals:
            lines.append("  Usage:")
            lines.append(self._usage_tracker.summary())

        return "\n".join(lines)


def get_active_tracker() -> UsageTracker | None:
    """Get the active usage tracker (for use in node functions)."""
    return _active_tracker.get()


def get_active_progress() -> ProgressTracker | None:
    """Get the active progress tracker (for use in node functions)."""
    return _active_progress.get()


def register_run(thread_id: str, graph_type: str, query: str = "") -> None:
    """Register a run so `aido runs`/`aido status` can discover it.

    Called right after thread_id generation, before any nodes run. TASK-0 T-03:
    upserts an ``aido.run_status`` row (``status='running'``) — the consolidation of
    the former ``runs.json`` + ``latest.json`` registries.
    """
    from aido import run_status_store

    run_status_store.register(thread_id, graph_type, query, time.time())


def read_all_status() -> list[dict]:
    """Read all live aido runs (with a written progress payload). Used by `aido status`.

    TASK-0 T-03: reads the ``aido.run_status`` rows where ``status='running'`` and
    the owning PID is alive, returning each run's ``detail`` payload (the same shape
    the former ``~/.aido/status/<thread>.json`` files held). Oldest-first.
    """
    from aido import run_status_store

    return run_status_store.read_running()


# --- Run logger (writes timestamped log for each CLI call) ---

_LOG_DIR = os.path.join(_aido_data_dir(), "logs")
_active_log: ContextVar[str | None] = ContextVar("_active_log", default=None)


def _init_run_log(thread_id: str) -> str:
    """Initialize a log file for a run. Returns the log path."""
    from aido.__version__ import version_info

    os.makedirs(_LOG_DIR, exist_ok=True)
    log_path = os.path.join(_LOG_DIR, f"{thread_id}.log")
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(
            f"=== {version_info()} run {thread_id} started at {time.strftime('%Y-%m-%d %H:%M:%S')} ===\n"
        )
    return log_path


def _log_call(backend: str, model: str | None, call_start: float, resp: CLIResponse) -> None:
    """Append a diagnostic log entry for a CLI call (best-effort)."""
    log_path = _active_log.get()
    if not log_path:
        return
    try:
        elapsed = time.time() - call_start
        tokens = ""
        if resp.usage:
            tokens_in = resp.usage.get("input_tokens", 0)
            tokens_out = resp.usage.get("output_tokens", 0)
            tokens = f" tokens={tokens_in}in/{tokens_out}out"

        status = "OK" if resp.success else f"ERR: {(resp.error or '')[:100]}"
        content_len = len(resp.content) if resp.content else 0
        ts = time.strftime("%H:%M:%S")

        line = (
            f"[{ts}] {backend}:{model or 'default'} "
            f"{elapsed:.1f}s {status} "
            f"content={content_len}ch{tokens}\n"
        )
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(line)
    except OSError:
        pass


# --- Log parsing & usage aggregation ---

# Pattern: [HH:MM:SS] backend:model elapsed_s status content=Nch tokens=Nin/Nout
_LOG_CALL_RE = re.compile(
    r"^\[[\d:]+\]\s+"
    r"(?P<backend>[\w-]+):(?P<model>\S+)\s+"
    r"(?P<elapsed>[\d.]+)s\s+"
    r"(?P<status>OK|ERR:\s*.+?)\s+"
    r"content=(?P<content>\d+)ch"
    r"(?:\s+tokens=(?P<tok_in>\d+)in/(?P<tok_out>\d+)out)?"
)

# Header: === aido X.Y.Z (gHASH) run THREAD_ID started at YYYY-MM-DD HH:MM:SS ===
_LOG_HEADER_RE = re.compile(
    r"^===.*run\s+(?P<thread_id>\w+)\s+started at\s+(?P<started_at>[\d-]+\s+[\d:]+)"
)


@dataclass
class LogCallEntry:
    """A single parsed CLI call from a log file."""

    backend: str
    model: str
    elapsed_s: float
    success: bool
    content_chars: int
    input_tokens: int
    output_tokens: int


@dataclass
class RunLog:
    """Parsed data from a single run log file."""

    thread_id: str
    started_at: str
    log_path: str
    calls: list[LogCallEntry] = field(default_factory=list)


def parse_run_log(log_path: str) -> RunLog | None:
    """Parse a run log file into structured data. Returns None if unparseable."""
    try:
        with open(log_path, encoding="utf-8") as f:
            lines = f.readlines()
    except OSError:
        return None

    if not lines:
        return None

    # Parse header
    header_match = _LOG_HEADER_RE.match(lines[0])
    if not header_match:
        return None

    run = RunLog(
        thread_id=header_match.group("thread_id"),
        started_at=header_match.group("started_at"),
        log_path=log_path,
    )

    for line in lines[1:]:
        m = _LOG_CALL_RE.match(line)
        if not m:
            continue
        run.calls.append(
            LogCallEntry(
                backend=m.group("backend"),
                model=m.group("model"),
                elapsed_s=float(m.group("elapsed")),
                success=m.group("status") == "OK",
                content_chars=int(m.group("content")),
                input_tokens=int(m.group("tok_in") or 0),
                output_tokens=int(m.group("tok_out") or 0),
            )
        )

    # D-5→(b): the raw log stays a file; materialize its parsed usage aggregates into
    # aido_obs.run_usage (best-effort — never let a substrate hiccup break log reading).
    from aido import run_usage_store

    run_usage_store.materialize(run)

    return run


def aggregate_usage(runs: list[RunLog]) -> dict:
    """Aggregate token usage across multiple runs.

    Returns dict keyed by backend, each with:
        input_tokens, output_tokens, calls, errors, elapsed_s,
        and a 'models' sub-dict with per-model breakdowns.
    """
    agg: dict[str, dict] = {}

    for run in runs:
        for call in run.calls:
            key = call.backend
            if key not in agg:
                agg[key] = {
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "calls": 0,
                    "errors": 0,
                    "elapsed_s": 0.0,
                    "models": {},
                }
            b = agg[key]
            b["input_tokens"] += call.input_tokens
            b["output_tokens"] += call.output_tokens
            b["calls"] += 1
            b["elapsed_s"] += call.elapsed_s
            if not call.success:
                b["errors"] += 1

            # Per-model breakdown
            if call.model not in b["models"]:
                b["models"][call.model] = {
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "calls": 0,
                    "errors": 0,
                    "elapsed_s": 0.0,
                }
            mb = b["models"][call.model]
            mb["input_tokens"] += call.input_tokens
            mb["output_tokens"] += call.output_tokens
            mb["calls"] += 1
            mb["elapsed_s"] += call.elapsed_s
            if not call.success:
                mb["errors"] += 1

    return agg


# --- Cost estimation ---

# Pricing per 1M tokens (input, output) by base model family.
_GEMINI_PRICING: dict[str, tuple[float, float]] = {
    "gemini-3.1-pro": (2.00, 12.00),
    "gemini-3-flash": (0.10, 0.40),
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-2.5-flash": (0.15, 0.60),
}


def _model_base_family(model: str) -> str | None:
    """Extract the base model family from a model alias for pricing lookup.

    Examples:
        "gemini-3.1-pro-medium"  -> "gemini-3.1-pro"
        "gemini-3-flash-low"     -> "gemini-3-flash"
        "gemini-2.5-pro"         -> "gemini-2.5-pro"
        "gemini-2.5-flash"       -> "gemini-2.5-flash"
        "sonnet"                 -> None  (Claude, no per-token cost)
    """
    for family in _GEMINI_PRICING:
        if model.startswith(family):
            return family
    return None


def estimate_costs(agg: dict) -> dict:
    """Estimate API costs from aggregated usage data.

    Returns dict with:
        "by_backend": {backend_key: cost_usd},
        "by_model": {model_name: {"input_cost": ..., "output_cost": ..., "total": ...}},
        "total": total_usd,
    """
    by_model: dict[str, dict[str, float]] = {}
    by_backend: dict[str, float] = {}
    total = 0.0

    for backend_key, bt in agg.items():
        backend_cost = 0.0
        for model, mb in bt.get("models", {}).items():
            family = _model_base_family(model)
            if not family:
                continue
            input_price, output_price = _GEMINI_PRICING[family]
            input_cost = mb["input_tokens"] / 1_000_000 * input_price
            output_cost = mb["output_tokens"] / 1_000_000 * output_price
            model_total = input_cost + output_cost
            by_model[model] = {
                "input_cost": input_cost,
                "output_cost": output_cost,
                "total": model_total,
            }
            backend_cost += model_total
        by_backend[backend_key] = backend_cost
        total += backend_cost

    return {"by_backend": by_backend, "by_model": by_model, "total": total}


def estimate_run_cost(run: RunLog) -> float:
    """Estimate cost for a single run."""
    cost = 0.0
    for call in run.calls:
        family = _model_base_family(call.model)
        if not family:
            continue
        input_price, output_price = _GEMINI_PRICING[family]
        cost += call.input_tokens / 1_000_000 * input_price
        cost += call.output_tokens / 1_000_000 * output_price
    return cost


def load_all_run_logs(days: int = 0) -> list[RunLog]:
    """Load and parse all run logs from ~/.aido/logs/.

    Args:
        days: If > 0, only include runs from the last N days.
    """
    log_dir = os.path.join(_aido_data_dir(), "logs")
    if not os.path.isdir(log_dir):
        return []

    cutoff = 0.0
    if days > 0:
        cutoff = time.time() - (days * 86400)

    runs = []
    for fname in sorted(os.listdir(log_dir)):
        if not fname.endswith(".log"):
            continue
        path = os.path.join(log_dir, fname)
        if cutoff and os.path.getmtime(path) < cutoff:
            continue
        run = parse_run_log(path)
        if run:
            runs.append(run)

    return runs


def log_event(message: str) -> None:
    """Append an event line to the active run log (best-effort)."""
    log_path = _active_log.get()
    if not log_path:
        return
    try:
        ts = time.strftime("%H:%M:%S")
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(f"[{ts}] {message}\n")
    except OSError:
        pass


def get_run_log_path() -> str | None:
    """Get the active run log path (for display in status/summary)."""
    return _active_log.get()


# Node I/O is intentionally local debug data: it remains available when Postgres is
# unavailable and is too verbose for routine database queries.
_NODE_IO_DIR = os.path.join(_aido_data_dir(), "node-io")

# Thread-local sequence counters to avoid O(n) directory listings per snapshot
_snapshot_seq: dict[str, int] = {}  # snap_dir -> next sequence number


def _next_seq(snap_dir: str, prefix: str = "") -> int:
    """Get the next sequence number for a snapshot directory. O(1) after first call."""
    key = f"{snap_dir}:{prefix}"
    if key not in _snapshot_seq:
        try:
            existing = [
                f
                for f in os.listdir(snap_dir)
                if f.endswith(".json") and (not prefix or f.startswith(prefix))
            ]
            _snapshot_seq[key] = len(existing)
        except OSError:
            _snapshot_seq[key] = 0
    seq = _snapshot_seq[key]
    _snapshot_seq[key] = seq + 1
    return seq


def get_node_io_dir(thread_id: str) -> str:
    """Return the local node-I/O directory path for a thread."""
    return os.path.join(_NODE_IO_DIR, thread_id)


def log_node_io(
    node_name: str,
    prompt: str,
    response_content: str,
    *,
    model: str = "",
    loop: int = 0,
    extra: dict | None = None,
) -> str | None:
    """Save a node's input prompt and output to a local debug file.

    Node I/O is saved to ~/.aido/node-io/{thread_id}/{seq}_{node}.json
    where seq is an auto-incrementing counter. Returns the snapshot path or None.
    """
    log_path = _active_log.get()
    if not log_path:
        return None

    thread_id = os.path.splitext(os.path.basename(log_path))[0]
    snap_dir = get_node_io_dir(thread_id)

    try:
        os.makedirs(snap_dir, exist_ok=True)
        seq = _next_seq(snap_dir)

        snap_path = os.path.join(snap_dir, f"{seq:03d}_{node_name}.json")
        snapshot = {
            "node": node_name,
            "model": model,
            "loop": loop,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "prompt_chars": len(prompt),
            "response_chars": len(response_content),
            "prompt": prompt[:50000],
            "response": response_content,  # No cap — retained debug data
        }
        if extra:
            snapshot["extra"] = extra

        with open(snap_path, "w", encoding="utf-8") as f:
            json.dump(snapshot, f, indent=2, ensure_ascii=False)

        log_event(
            f"[snapshot] {node_name} → {os.path.basename(snap_path)} ({len(prompt)}→{len(response_content)} chars)"
        )
        return snap_path
    except OSError:
        return None


# --- Run metadata (cumulative time tracking across pause/resume) ---

_PAUSE_DIR = os.path.join(_aido_data_dir(), "pause")


class RunMetadata:
    """Track cumulative run time across pause/resume cycles.

    Stores decomposed timing:
    - **llm_time_s**: Time waiting for LLM subprocess calls (from UsageTracker)
    - **orchestration_time_s**: Our code — prompt building, state mgmt, file I/O
    - **pause_time_s**: Time spent paused waiting for user

    Persisted to ``aido.run_status.run_metadata``.
    """

    def __init__(self, thread_id: str):
        self.thread_id = thread_id
        self.sessions: list[dict] = []
        self.pause_count: int = 0
        self._current_session_start: float = 0

    @classmethod
    def load_or_create(cls, thread_id: str) -> RunMetadata:
        """Load existing metadata or create fresh."""
        meta = cls(thread_id)
        from aido.run_status_store import load_run_metadata

        data = load_run_metadata(thread_id)
        if data:
            meta.sessions = data.get("sessions", [])
            meta.pause_count = data.get("pause_count", 0)
            return meta

        return meta

    def start_session(self) -> None:
        """Start a new run/resume session."""
        self._current_session_start = time.monotonic()
        self.sessions.append(
            {
                "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "ended_at": None,
                "wall_clock_s": 0,
                "llm_time_s": 0,
                "orchestration_time_s": 0,
            }
        )
        self.save()

    def end_session(self, usage_tracker=None, paused: bool = False) -> None:
        """End the current session and calculate decomposed timing."""
        if not self.sessions or self._current_session_start == 0:
            return

        elapsed = time.monotonic() - self._current_session_start
        session = self.sessions[-1]
        session["ended_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        session["wall_clock_s"] = round(elapsed, 1)

        # Extract LLM call time from usage tracker
        llm_time = 0.0
        if usage_tracker and hasattr(usage_tracker, "totals"):
            for backend_totals in usage_tracker.totals.values():
                if isinstance(backend_totals, dict):
                    llm_time += backend_totals.get("duration_ms", 0) / 1000
        session["llm_time_s"] = round(llm_time, 1)
        session["orchestration_time_s"] = round(max(0, elapsed - llm_time), 1)

        if paused:
            self.pause_count += 1

        self._current_session_start = 0
        self.save()

    @property
    def total_wall_clock_s(self) -> float:
        """Total wall-clock time across all sessions."""
        return sum(s.get("wall_clock_s", 0) for s in self.sessions)

    @property
    def total_llm_time_s(self) -> float:
        """Total time spent in LLM calls across all sessions."""
        return sum(s.get("llm_time_s", 0) for s in self.sessions)

    @property
    def total_orchestration_time_s(self) -> float:
        """Total orchestration overhead across all sessions."""
        return sum(s.get("orchestration_time_s", 0) for s in self.sessions)

    @property
    def total_pause_time_s(self) -> float:
        """Estimated pause time — gap between session end and next session start."""
        pause = 0.0
        for i in range(len(self.sessions) - 1):
            ended = self.sessions[i].get("ended_at")
            started = self.sessions[i + 1].get("started_at")
            if ended and started:
                try:
                    from datetime import UTC, datetime

                    t_end = datetime.strptime(ended, "%Y-%m-%dT%H:%M:%S").replace(tzinfo=UTC)
                    t_start = datetime.strptime(started, "%Y-%m-%dT%H:%M:%S").replace(tzinfo=UTC)
                    gap = (t_start - t_end).total_seconds()
                    if gap > 0:
                        pause += gap
                except (ValueError, TypeError):
                    pass
        return round(pause, 1)

    def summary(self) -> str:
        """Human-readable timing summary."""

        def _fmt(secs: float) -> str:
            if secs < 60:
                return f"{secs:.0f}s"
            mins = int(secs // 60)
            secs_rem = secs % 60
            return f"{mins}m {secs_rem:.0f}s"

        wall = self.total_wall_clock_s
        llm = self.total_llm_time_s
        orch = self.total_orchestration_time_s
        pause = self.total_pause_time_s

        lines = [f"Total wall clock:    {_fmt(wall)} (across {len(self.sessions)} session(s))"]
        if wall > 0:
            lines.append(f"  LLM calls:         {_fmt(llm)} ({llm / wall * 100:.0f}%)")
            lines.append(f"  Orchestration:     {_fmt(orch)} ({orch / wall * 100:.0f}%)")
        if pause > 0:
            lines.append(f"  Paused:            {_fmt(pause)}")
        if self.pause_count > 0:
            lines.append(f"  Pause count:       {self.pause_count}")
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "thread_id": self.thread_id,
            "sessions": self.sessions,
            "pause_count": self.pause_count,
            "total_wall_clock_s": self.total_wall_clock_s,
            "total_llm_time_s": self.total_llm_time_s,
            "total_orchestration_time_s": self.total_orchestration_time_s,
            "total_pause_time_s": self.total_pause_time_s,
        }

    def save(self) -> None:
        """Persist timing to run_status."""
        from aido.run_status_store import write_run_metadata

        write_run_metadata(self.thread_id, self.to_dict())


def is_paused(thread_id: str) -> bool:
    """Check if a pause has been requested for this thread.

    TASK-0 T-03: reads the ``paused`` flag on the ``aido.run_status`` row (was a
    signal file under ``~/.aido/pause/``). Degrades to False if the substrate is
    unreachable — an outage must not wedge a run in a phantom pause.
    """
    from aido import run_status_store

    return run_status_store.is_paused(thread_id)


def request_pause(thread_id: str) -> None:
    """Request a pause for a running thread (sets the paused flag)."""
    from aido import run_status_store

    run_status_store.set_paused(thread_id, True)
    log.info("cli", msg=f"Pause requested for thread {thread_id}")
    log.info("cli", msg="The run will pause after the current node completes.")


def clear_pause(thread_id: str) -> None:
    """Clear a pause request (on resume)."""
    from aido import run_status_store

    run_status_store.set_paused(thread_id, False)


def _find_cli(name: str, env_var: str) -> str:
    """Find a CLI executable, checking env var override first."""
    return os.environ.get(env_var, name)


def _invoke_foundry(
    prompt: str,
    *,
    model: str,
    system_prompt: str | None,
    call_start: float,
    grant: AuthGrant,
) -> CLIResponse:
    """Run one pre-authorized Foundry turn through the transport registry path."""
    from aido.research.backends import make_foundry_backend, resolve_claude_model

    model_id = resolve_claude_model(model, provider="foundry")
    try:
        backend = make_foundry_backend(grant)
        if backend is None:
            raise RuntimeError("Foundry transport credentials are not configured")
        response = backend.create(
            model=model_id,
            messages=[{"role": "user", "content": prompt}],
            system=system_prompt or "",
            max_tokens=8192,
        )
        text = ""
        for block in getattr(response, "content", []):
            if getattr(block, "type", "") == "text":
                text += block.text
        usage_obj = getattr(response, "usage", None)
        usage = None
        if usage_obj is not None:
            usage = {
                "input_tokens": getattr(usage_obj, "input_tokens", 0),
                "output_tokens": getattr(usage_obj, "output_tokens", 0),
            }
        resp = CLIResponse(
            content=text,
            model=model_id,
            backend="foundry-api",
            success=True,
            usage=usage,
            duration_ms=int((time.time() - call_start) * 1000),
        )
        _record_to_active_tracker(resp, "foundry:haiku")
        _log_call("foundry-api", model, call_start, resp)
        return resp
    except Exception as exc:  # noqa: BLE001
        resp = CLIResponse(
            content="",
            model=model or "haiku",
            backend="foundry-api",
            success=False,
            error=str(exc),
            duration_ms=int((time.time() - call_start) * 1000),
        )
        _record_to_active_tracker(resp, "foundry:haiku")
        _log_call("foundry-api", model, call_start, resp)
        return resp


def _legacy_invoke_claude_transport(
    prompt: str,
    *,
    model: str | None = None,
    max_turns: int = 1,
    system_prompt: str | None = None,
    allowed_tools: list[str] | None = None,
    timeout_s: int | None = None,
    effort: str | None = None,
) -> CLIResponse:
    """Invoke Claude Code CLI in headless mode (uses Max subscription quota).

    Args:
        prompt: The prompt to send.
        model: Model override (e.g., "sonnet", "opus", "haiku").
        max_turns: Max agentic turns (default 1 for single response).
        system_prompt: Optional system prompt to append.
        allowed_tools: Optional list of allowed tools.
        effort: Thinking effort level ("low", "medium", "high", "max").

    A Foundry route is selected solely by the transport registry.  It is then
    authorized by the shared resolver before any transport is constructed.
    """
    from aido.auth import _foundry_credentials_available, resolve_auth
    from aido.families import Family
    from aido.model_registry import BackendModelMismatchError, select_backend
    from aido.research.backends import resolve_claude_model

    call_start = time.time()

    # Registry-driven routing: unknown models have no declared transport and
    # therefore use the subscription CLI path rather than a name-based guess.
    if model is not None:
        resolved = resolve_claude_model(model)
        try:
            backend_name = select_backend(resolved)
        except BackendModelMismatchError:
            backend_name = None
        if backend_name == "foundry" and _foundry_credentials_available():
            if max_turns > 1:
                raise ValueError("Foundry transport supports only single-turn Claude requests")
            grant = resolve_auth(Family.CLAUDE, model=resolved, endpoint="messages")
            return _invoke_foundry(
                prompt,
                model=model,
                system_prompt=system_prompt,
                call_start=call_start,
                grant=grant,
            )

    cli = _find_cli("claude", "CLAUDE_CLI")
    # Multi-turn sessions use stream-json so all assistant text blocks are captured.
    # With --output-format json, only the final `result` field is returned — which is
    # the last narration between tool calls, not the substantive compiled output.
    # stream-json emits one event per line; we extract all assistant text blocks and
    # return the longest one (the compiled report is always the longest block).
    use_stream = max_turns > 1
    output_format = "stream-json" if use_stream else "json"
    cmd = [cli, "-p", prompt, "--output-format", output_format, "--max-turns", str(max_turns)]

    if model:
        cmd.extend(["--model", model])
    if effort:
        cmd.extend(["--effort", effort])
    if system_prompt:
        cmd.extend(["--append-system-prompt", system_prompt])
    if allowed_tools:
        cmd.extend(["--allowed-tools", ",".join(allowed_tools)])

    # Strip Claude env vars to allow nested invocation
    env = {k: v for k, v in os.environ.items() if k not in ("CLAUDECODE", "CLAUDE_CODE_ENTRYPOINT")}

    effective_timeout = timeout_s or 1800

    try:
        with _claude_subprocess_sem:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=effective_timeout,
                stdin=subprocess.DEVNULL,  # Prevent CLI from hanging on stdin read
                cwd=_require_aido_project_root(),  # TASK-0 guard: no silent "." fallback
                env=env,
                check=False,
            )

        if result.returncode != 0:
            resp = CLIResponse(
                content="",
                model=model or "default",
                backend="claude-code",
                success=False,
                error=result.stderr.strip() or f"Exit code {result.returncode}",
                duration_ms=int((time.time() - call_start) * 1000),
            )
            _record_to_active_tracker(resp, f"claude:{model or 'default'}")
            _log_call("claude", model, call_start, resp)
            return resp

        usage = None
        duration_ms = None
        cost_usd = None
        content = ""

        if use_stream:
            # Parse stream-json: one JSON event per line.
            # Collect all assistant text blocks; return the longest (the compiled report).
            # Narrations between tool calls are short; the actual output is the longest block.
            text_blocks: list[str] = []
            hit_max_turns = False
            for raw_line in result.stdout.splitlines():
                stripped = raw_line.strip()
                if not stripped:
                    continue
                try:
                    event = json.loads(stripped)
                except json.JSONDecodeError:
                    continue
                etype = event.get("type", "")
                if etype == "assistant":
                    for block in event.get("message", {}).get("content", []):
                        if block.get("type") == "text":
                            text = block["text"].strip()
                            if text:
                                text_blocks.append(text)
                elif etype == "result":
                    usage = event.get("usage")
                    duration_ms = event.get("duration_ms")
                    cost_usd = event.get("total_cost_usd")
                    if event.get("subtype") == "error_max_turns":
                        hit_max_turns = True
            if text_blocks:
                content = max(text_blocks, key=len)
            if hit_max_turns and not content:
                return CLIResponse(
                    content="",
                    model=model or "default",
                    backend="claude-code",
                    success=False,
                    error=f"Claude hit max_turns ({max_turns}) before completing — increase max_turns for this task",
                    usage=usage,
                    duration_ms=duration_ms,
                    cost_usd=cost_usd,
                )
        else:
            # Single-turn: use json output format, extract result field.
            try:
                data = json.loads(result.stdout)
                if isinstance(data, dict):
                    usage = data.get("usage")
                    duration_ms = data.get("duration_ms")
                    cost_usd = data.get("total_cost_usd")
                    # TASK-0 T-06: harvest the concrete resolved id the CLI ran
                    # (modelUsage keyed by real model) for the currency INFO. Fail-open.
                    try:
                        from aido.tracking.model_currency import (
                            record_from_response,
                        )

                        record_from_response(data.get("modelUsage"))
                    except Exception:  # noqa: BLE001, S110 — telemetry must never break a call
                        pass

                # Handle max_turns cutoff — Claude was mid-tool-call when stopped
                if isinstance(data, dict) and data.get("subtype") == "error_max_turns":
                    content = data.get("result", "")
                    if not content:
                        return CLIResponse(
                            content="",
                            model=model or "default",
                            backend="claude-code",
                            success=False,
                            error=f"Claude hit max_turns ({max_turns}) before completing — increase max_turns for this task",
                            usage=usage,
                            duration_ms=duration_ms,
                            cost_usd=cost_usd,
                        )
                else:
                    content = (
                        data.get("result", result.stdout)
                        if isinstance(data, dict)
                        else result.stdout
                    )
            except json.JSONDecodeError:
                content = result.stdout.strip()

        resp = CLIResponse(
            content=content,
            model=model or "default",
            backend="claude-code",
            success=True,
            usage=usage,
            duration_ms=duration_ms or int((time.time() - call_start) * 1000),
            cost_usd=cost_usd,
        )
        _record_to_active_tracker(resp, f"claude:{model or 'default'}")
        _log_call("claude", model, call_start, resp)
        return resp

    except subprocess.TimeoutExpired:
        resp = CLIResponse(
            content="",
            model=model or "default",
            backend="claude-code",
            success=False,
            error=f"Claude Code CLI timed out ({effective_timeout}s)",
            duration_ms=int((time.time() - call_start) * 1000),
        )
        _record_to_active_tracker(resp, f"claude:{model or 'default'}")
        _log_call("claude", model, call_start, resp)
        return resp
    except FileNotFoundError:
        resp = CLIResponse(
            content="",
            model=model or "default",
            backend="claude-code",
            success=False,
            error=f"Claude Code CLI not found: {cli}",
        )
        _log_call("claude", model, call_start, resp)
        return resp


def fix_markdown_lint(file_path: str) -> bool:
    """Fix common markdown issues, then run markdownlint-cli2 --fix (best-effort).

    Always applies Python-based fixes first (reliable), then optionally runs
    markdownlint-cli2 for additional auto-fixes.
    """
    # Python-based fixes — always run, no external dependency
    try:
        with open(file_path) as f:
            lines = f.readlines()
        changed = False
        # MD041: First line must be H1 (not H2+)
        if lines and lines[0].startswith("## "):
            lines[0] = "#" + lines[0][1:]  # "## X" → "# X"
            changed = True
        # MD001: Heading levels increment by one (fix H1 → H3 jump)
        if len(lines) > 2 and lines[0].startswith("# ") and lines[2].startswith("### "):
            lines[2] = "#" + lines[2][1:]  # "### X" → "## X"
            changed = True
        if changed:
            with open(file_path, "w") as f:
                f.writelines(lines)
    except OSError:
        pass

    # markdownlint-cli2 — additional fixes if available
    try:
        subprocess.run(
            ["markdownlint-cli2", "--fix", file_path],
            capture_output=True,
            text=True,
            timeout=10,
            stdin=subprocess.DEVNULL,
            check=False,
        )
        return True
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        return False


def _legacy_invoke_gemini_transport(
    prompt: str,
    *,
    model: str | None = None,
    timeout_s: int | None = None,
) -> CLIResponse:
    """Invoke Gemini with 3-tier auth fallback chain (native aido client).

    Uses aido.gemini.client.run_gemini: OAuth CLI → free API key → paid API key.
    Falls back to subprocess-based gemini CLI if the native client is unavailable.

    Args:
        prompt: The prompt to send.
        model: Model to use (aido alias or full model ID).
    """
    call_start = time.time()
    effective_timeout = timeout_s or 1800
    effective_model: str = model or "pro"

    try:
        from aido.gemini.client import run_gemini as _run_gemini

        result = _run_gemini(
            prompt,
            model=effective_model,
            timeout_s=effective_timeout,
        )
        usage = None
        if result.input_tokens is not None or result.output_tokens is not None:
            usage = {
                "input_tokens": result.input_tokens or 0,
                "output_tokens": result.output_tokens or 0,
                "total_tokens": result.total_tokens or 0,
            }
        cli_model = effective_model
        if model:
            cli_model, _ = _parse_gemini_alias(model)
        resp = CLIResponse(
            content=result.content,
            model=result.model or effective_model,
            backend="gemini",
            success=result.success,
            error=result.error or None,
            usage=usage,
            duration_ms=result.duration_ms or int((time.time() - call_start) * 1000),
        )
        _record_to_active_tracker(resp, f"gemini:{cli_model}")
        _log_call("gemini", cli_model, call_start, resp)
        return resp
    except ImportError:
        pass  # fall through to subprocess-based CLI (should not happen in normal use)

    cli = _find_cli("gemini", "GEMINI_CLI")
    cmd = [cli, "-p", prompt, "-o", "json"]

    if model:
        # Translate aido aliases (e.g. gemini-3.1-pro-low) to CLI model IDs
        # (e.g. gemini-3.1-pro-preview). The CLI doesn't understand thinking-level suffixes.
        _thinking: str | None
        cli_model, _thinking = _parse_gemini_alias(model)
        cmd.extend(["--model", cli_model])

    try:
        # Use Popen with stderr monitoring to detect capacity errors early.
        # The Gemini CLI retries internally on 429/capacity errors with 5-11s
        # backoff, which can burn the entire timeout (240s) for nothing.
        # By monitoring stderr, we detect "exhausted your capacity" within
        # seconds and kill the process, letting the fallback chain try API.
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            stdin=subprocess.DEVNULL,
            text=True,
            cwd=_require_aido_project_root(),  # TASK-0 guard: no silent "." fallback
        )

        # Stderr monitor: accumulates stderr and signals early kill on quota errors
        stderr_lines: list[str] = []
        early_kill = threading.Event()

        def _monitor_stderr():
            assert proc.stderr is not None
            for line in proc.stderr:
                stderr_lines.append(line)
                if "exhausted your capacity" in line or "exhausted capacity" in line:
                    early_kill.set()

        monitor = threading.Thread(target=_monitor_stderr, daemon=True)
        monitor.start()

        # Wait for either: process completion, timeout, or early kill signal
        try:
            # Poll in short intervals so we can check early_kill
            deadline = time.time() + effective_timeout
            while proc.poll() is None:
                remaining = deadline - time.time()
                if remaining <= 0:
                    proc.kill()
                    proc.wait(timeout=5)
                    raise subprocess.TimeoutExpired(cmd, effective_timeout)
                if early_kill.wait(timeout=min(1.0, remaining)):
                    # Capacity error detected — kill immediately
                    elapsed = time.time() - call_start
                    proc.kill()
                    proc.wait(timeout=5)
                    monitor.join(timeout=2)
                    stderr_text = "".join(stderr_lines).strip()
                    error_msg = f"capacity_early_kill: {stderr_text[:300]}"
                    log_event(
                        f"[gemini] {model} capacity limit detected in "
                        f"{elapsed:.1f}s — killed early (saved "
                        f"{effective_timeout - elapsed:.0f}s)"
                    )
                    resp = CLIResponse(
                        content="",
                        model=model or "default",
                        backend="gemini-cli",
                        success=False,
                        error=error_msg,
                        duration_ms=int(elapsed * 1000),
                    )
                    _record_to_active_tracker(resp, f"gemini:{model or 'default'}")
                    _log_call("gemini", model, call_start, resp)
                    return resp
        except subprocess.TimeoutExpired:
            monitor.join(timeout=2)
            stderr_text = "".join(stderr_lines).strip()

            from aido.research_config import _is_capacity_error, _is_quota_error

            if stderr_text and _is_capacity_error(stderr_text):
                error_msg = f"capacity_timeout: {stderr_text[:300]}"
                log_event(
                    f"[gemini] {model} timed out during capacity limit "
                    f"({effective_timeout}s) — transient, no circuit breaker"
                )
            elif stderr_text and _is_quota_error(stderr_text):
                error_msg = f"quota_timeout: {stderr_text[:300]}"
                log_event(
                    f"[gemini] {model} timed out due to quota exhaustion "
                    f"({effective_timeout}s) — stderr: {stderr_text[:200]}"
                )
            else:
                error_msg = f"Gemini CLI timed out ({effective_timeout}s)"
                if stderr_text:
                    log_event(f"[gemini] {model} timeout stderr: {stderr_text[:200]}")

            resp = CLIResponse(
                content="",
                model=model or "default",
                backend="gemini-cli",
                success=False,
                error=error_msg,
                duration_ms=int((time.time() - call_start) * 1000),
            )
            _record_to_active_tracker(resp, f"gemini:{model or 'default'}")
            _log_call("gemini", model, call_start, resp)
            return resp

        # Process completed normally
        monitor.join(timeout=2)
        stdout_text = proc.stdout.read() if proc.stdout else ""
        stderr_text = "".join(stderr_lines).strip()

        if proc.returncode != 0:
            resp = CLIResponse(
                content="",
                model=model or "default",
                backend="gemini-cli",
                success=False,
                error=stderr_text or f"Exit code {proc.returncode}",
                duration_ms=int((time.time() - call_start) * 1000),
            )
            _record_to_active_tracker(resp, f"gemini:{model or 'default'}")
            _log_call("gemini", model, call_start, resp)
            return resp

        # Parse JSON output — Gemini CLI returns {response, stats} with -o json
        usage = None
        duration_ms = None
        try:
            data = json.loads(stdout_text)
            # Gemini CLI JSON format varies — extract text content
            if isinstance(data, list):
                content = (
                    "\n".join(
                        part.get("text", "")
                        for item in data
                        for part in (item.get("parts", []) if isinstance(item, dict) else [])
                        if isinstance(part, dict)
                    )
                    or stdout_text.strip()
                )
            elif isinstance(data, dict):
                content = data.get("text", data.get("response", stdout_text.strip()))
                # Extract usage from stats.models.<model>.tokens
                stats_block = data.get("stats", {})
                models_block = stats_block.get("models", {})
                for model_stats in models_block.values():
                    tokens = model_stats.get("tokens", {})
                    if tokens:
                        usage = {
                            "input_tokens": tokens.get("input", 0),
                            "output_tokens": tokens.get("candidates", 0),
                            "cached_tokens": tokens.get("cached", 0),
                            "thinking_tokens": tokens.get("thoughts", 0),
                            "total_tokens": tokens.get("total", 0),
                        }
                    api = model_stats.get("api", {})
                    if api:
                        duration_ms = api.get("totalLatencyMs")
                    break  # Take first model's stats
            else:
                content = stdout_text.strip()
        except json.JSONDecodeError:
            content = stdout_text.strip()

        resp = CLIResponse(
            content=content,
            model=model or "default",
            backend="gemini-cli",
            success=True,
            usage=usage,
            duration_ms=duration_ms or int((time.time() - call_start) * 1000),
        )
        _record_to_active_tracker(resp, f"gemini:{model or 'default'}")
        _log_call("gemini", model, call_start, resp)
        return resp
    except FileNotFoundError:
        resp = CLIResponse(
            content="",
            model=model or "default",
            backend="gemini-cli",
            success=False,
            error=f"Gemini CLI not found: {cli}",
        )
        _log_call("gemini", model, call_start, resp)
        return resp


# pragma: no mutate end


def _authorized_invoke(target, request):  # type: ignore[no-untyped-def]
    """Obtain the narrow composition-root capability for one retained wrapper call."""
    from aido.dispatch import build_authorized_invoke, build_dispatcher

    return build_authorized_invoke(build_dispatcher())(target, request)


def _as_cli_response(response):  # type: ignore[no-untyped-def]
    return CLIResponse(
        content=response.content,
        model=response.model,
        backend=response.backend,
        success=response.success,
        error=response.error,
        usage=response.usage,
    )


def invoke_claude(
    prompt: str,
    *,
    model: str | None = None,
    max_turns: int = 1,
    system_prompt: str | None = None,
    allowed_tools: list[str] | None = None,
    timeout_s: int | None = None,
    effort: str | None = None,
) -> CLIResponse:
    """Delegate one fixed Claude messages turn to ``AuthorizedInvoke``."""
    from aido.auth import CallTarget, Operation
    from aido.backends.turn import TurnRequest
    from aido.families import Family

    effective_model = model or "sonnet"
    return _as_cli_response(
        _authorized_invoke(
            CallTarget(Family.CLAUDE, Operation.GENERAL, effective_model, "messages"),
            TurnRequest(
                prompt,
                effective_model,
                system_prompt=system_prompt,
                max_turns=max_turns,
                effort=effort,
                allowed_tools=tuple(allowed_tools) if allowed_tools else None,
                timeout_s=timeout_s,
            ),
        )
    )


def invoke_gemini(
    prompt: str,
    *,
    model: str | None = None,
    timeout_s: int | None = None,
) -> CLIResponse:
    """Delegate one fixed Gemini messages turn to ``AuthorizedInvoke``."""
    from aido.auth import CallTarget, Operation
    from aido.backends.turn import TurnRequest
    from aido.families import Family

    effective_model = model or "pro"
    return _as_cli_response(
        _authorized_invoke(
            CallTarget(Family.GEMINI, Operation.GENERAL, effective_model, "messages"),
            TurnRequest(prompt, effective_model, timeout_s=timeout_s),
        )
    )


# pragma: no mutate start

# --- Gemini REST API backend (fallback, uses API key quota) ---

# Regex for 3.x aliases: gemini-3-flash-low, gemini-3.1-pro-medium, etc.
_ALIAS_RE = re.compile(
    r"^(gemini-3[\.\d]*-(?:flash|pro))"  # base: gemini-3-flash or gemini-3.1-pro
    r"-(minimal|low|medium|high)$"  # thinking level suffix
)

_PREVIEW_RE = re.compile(
    r"^(gemini-3[\.\d]*-(?:flash|pro))-preview$"  # raw preview name
)


def _parse_gemini_alias(model_alias: str) -> tuple[str, str | None]:
    """Parse a gemini-cli alias into (base_model, thinking_level).

    Examples:
        "gemini-3-flash-low"      -> ("gemini-3-flash-preview", "low")
        "gemini-3.1-pro-medium"   -> ("gemini-3.1-pro-preview", "medium")
        "gemini-3-flash-preview"  -> ("gemini-3-flash-preview", None)
        "gemini-2.5-pro"          -> ("gemini-2.5-pro", None)
    """
    # Check for thinking-level alias (e.g. gemini-3-flash-low)
    m = _ALIAS_RE.match(model_alias)
    if m:
        base = m.group(1)
        level = m.group(2)
        return f"{base}-preview", level

    # Check for raw preview name (no thinking level embedded)
    m = _PREVIEW_RE.match(model_alias)
    if m:
        return model_alias, None

    # Non-3.x model (gemini-2.5-pro, gemini-2.5-flash, etc.) — no thinking config
    return model_alias, None


# Gemini paid/free API calls are routed through the authorized dispatcher.  Keeping
# these public helpers as delegations preserves their call sites without leaving an
# ambient-key transport path in this module.


def check_gemini_api(validate: bool = False) -> tuple[bool, str]:
    """Report whether the resolver permits Gemini interactions on this machine."""
    from aido.auth import AuthError, check_family_available
    from aido.families import Family

    try:
        check_family_available(Family.GEMINI)
    except AuthError as exc:
        return False, str(exc)
    return True, "OK (authorized route available)" if validate else "OK"


def invoke_interactions_api(
    prompt: str,
    *,
    model: str,
    timeout_s: int | None = None,
) -> CLIResponse:
    """Delegate an interactions operation to the authorized dispatch path."""
    from aido.auth import CallTarget, Operation
    from aido.backends.turn import TurnRequest
    from aido.families import Family

    return _as_cli_response(
        _authorized_invoke(
            CallTarget(Family.GEMINI, Operation.GEMINI_INTERACTIONS, model, "interactions"),
            TurnRequest(prompt, model, timeout_s=timeout_s),
        )
    )


# pragma: no mutate end
