"""CLI entry point for the LangGraph orchestrator.

Usage:
    aido research "How does pathfinding work in hex grids?"
    aido research "topic" --loops 3
    aido research "topic" --report path/to/report.md
    aido review
    aido review "focus on security"
    aido build
    aido build --target rust
    aido tests
    aido tests --target python
    aido implement --jira PROJ-1 "E1: Resource Registry — 8 string-keyed resources"
    aido resume <thread-id>
"""

import warnings

warnings.filterwarnings("ignore", message="urllib3.*doesn't match a supported version")
warnings.filterwarnings("ignore", message="Core Pydantic V1 functionality.*Python 3\\.14")

import argparse
import logging
import os
import re as _re

# Silence LangSmith rate limit noise (free tier exceeded)
logging.getLogger("langsmith.client").setLevel(logging.ERROR)
logging.getLogger("langsmith.utils").setLevel(logging.CRITICAL)
os.environ.setdefault("LANGSMITH_TRACING", "false")
import sys
import time
import uuid

import structlog
from dotenv import load_dotenv

from aido.cli_backends import (
    MonitorState,
    ProgressTracker,
    RunMetadata,
    UsageTracker,
    _active_log,
    _aido_data_dir,
    _init_run_log,
    _is_pid_alive,
    apply_hot_config,
    clear_pause,
    get_node_io_dir,
    is_paused,
    load_hot_config,
    log_event,
    read_all_status,
    register_run,
    request_pause,
)
from aido.optional_deps import MissingPlatformError, platform_env, platform_env_name

# Nodes that must never be interrupted by total-run timeout.
# The gap_analysis_min_remaining_s config is the primary time control.
_PROTECTED_NODES = frozenset({"merge_findings", "commit_report", "commit_report_node"})

from aido.depth import DEPTH_NORMAL, MODE_DUAL, MODE_SOLO
from aido.families import Family
from aido.node_calls import call_turn

log = structlog.get_logger("aido.cli")


def _cmd_canonical_vendor(args: argparse.Namespace) -> int:
    """Run an explicit source-tree canonical vendoring command."""
    try:
        from aido.canonical_vendor import (
            FRESHNESS_EXIT_DRIFT,
            FRESHNESS_EXIT_ERROR,
            FRESHNESS_EXIT_FRESH,
            CanonicalVendorError,
            check_locked,
            freshness,
            update,
        )
    except ImportError:
        log.error("canonical_vendor_unavailable")
        return 1

    try:
        if args.canonical_vendor_command == "update":
            payload = update()
            log.info("canonical_vendor_updated", oid=payload["source"]["resolved_oid"])
        elif args.canonical_vendor_command == "check":
            check_locked()
            log.info("canonical_vendor_locked_check_passed")
        else:
            drift = freshness(ref=args.ref)
            log.info("canonical_vendor_freshness", drift=drift)
            return FRESHNESS_EXIT_DRIFT if drift else FRESHNESS_EXIT_FRESH
    except CanonicalVendorError as exc:
        log.error("canonical_vendor_error", msg=str(exc))
        return FRESHNESS_EXIT_ERROR
    return 0


def _query_to_slug(query: str) -> str:
    """Generate a concise kebab-case file name from a research query using haiku.

    Calls haiku to produce a 3-5 word descriptive slug. Falls back to
    mechanical word extraction if the LLM call fails.
    """
    import re

    slug_prompt = (
        "Generate a concise kebab-case file name (max 50 chars) for a research document "
        "about this topic. Capture the core subject — be specific, not generic. "
        "Output ONLY the slug, nothing else.\n\n"
        f"Topic: {query[:200]}\n\n"
        "Examples:\n"
        "- 'marl-reward-shaping-4x-games'\n"
        "- 'curriculum-learning-hierarchical-actions'\n"
        "- 'ecs-vs-oop-strategy-engines'\n"
        "- 'lanchester-combat-resolution-models'\n"
        "- 'sanctions-modeling-computational-ir'\n"
        "- 'perspective-rotation-storm-lenses'\n"
    )
    response = call_turn(None, slug_prompt, family=Family.CLAUDE, model="haiku", max_turns=1)
    if response.success and response.content:
        # Clean: strip whitespace, backticks, quotes, .md extension
        slug = response.content.strip().strip("`\"'").removesuffix(".md").strip()
        # Validate: only allow lowercase alphanumeric and hyphens
        slug = re.sub(r"[^a-z0-9-]", "", slug.lower())
        slug = re.sub(r"-+", "-", slug).strip("-")
        if 5 < len(slug) < 80:
            return slug

    # Fallback: mechanical slug from first meaningful words
    return _query_to_slug_fallback(query)


def _query_to_slug_fallback(query: str, max_chars: int = 60) -> str:
    """Fallback slug generation — strips stop words, keeps meaningful terms."""
    import re

    stop = {
        "a",
        "an",
        "the",
        "and",
        "or",
        "but",
        "in",
        "on",
        "at",
        "to",
        "for",
        "of",
        "with",
        "by",
        "from",
        "how",
        "what",
        "when",
        "where",
        "which",
        "that",
        "this",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "have",
        "has",
        "had",
        "do",
        "does",
        "did",
        "will",
        "would",
        "could",
        "should",
        "may",
        "might",
        "shall",
        "can",
        "vs",
        "etc",
    }
    clean = re.sub(r"[^a-z0-9\s-]", "", query.lower())
    words = [w for w in clean.split() if w not in stop and len(w) > 1]
    parts: list[str] = []
    length = 0
    for word in words:
        added = len(word) + (1 if parts else 0)
        if length + added > max_chars:
            break
        parts.append(word)
        length += added
    return "-".join(parts) or "research"


from datetime import UTC

from aido.nodes import _extract_jira_section


def _extract_stub_prompt(report_path: str) -> str | None:
    """Extract the research prompt from a stub doc's Appendix section.

    Returns the prompt string if the file has status: stub and a code block in
    the Appendix: Research Prompt section, otherwise None.
    """
    try:
        with open(report_path) as f:
            content = f.read()
    except FileNotFoundError:
        return None

    if not _re.search(r"^status:\s*stub", content, _re.MULTILINE):
        return None

    appendix_match = _re.search(
        r"##\s+Appendix:\s+Research Prompt.*?```(?:\w*\n)?(.*?)```",
        content,
        _re.DOTALL | _re.IGNORECASE,
    )
    if not appendix_match:
        return None

    prompt = appendix_match.group(1).strip()
    return prompt or None


def _register_stub_if_needed(report_path: str, project: str) -> str:
    """Register a stub doc in the DB and inject R-N into file frontmatter + appendix.

    Idempotent: if the file already has registry_id in frontmatter, returns the
    existing ID without re-registering. Returns "" on failure or if not a stub.
    """
    import subprocess
    from pathlib import Path

    path = Path(report_path)
    if not path.exists():
        return ""

    text = path.read_text(encoding="utf-8")

    # Already registered — return existing ID
    m = _re.search(r"^registry_id:\s*(\S+)", text, _re.MULTILINE)
    if m:
        return m.group(1)

    # Only auto-register stub docs
    if not _re.search(r"^status:\s*stub", text, _re.MULTILINE):
        return ""

    try:
        from aido.graphs_prompt_draft import _create_draft_row, _get_next_registry_id

        rid = _get_next_registry_id(project)
        prompt_snippet = _extract_stub_prompt(str(path)) or ""
        _create_draft_row(rid, project, prompt_snippet[:200])
    except Exception as exc:  # noqa: BLE001 — stub registration must fail open when the DB is unavailable
        log.warning("register_stub", msg=f"  [register] DB registration failed: {exc}")
        return ""

    def _inject_field(t: str, field: str, value: str) -> str:
        pat = rf"^{_re.escape(field)}:.*$"
        if _re.search(pat, t, _re.MULTILINE):
            return _re.sub(pat, f"{field}: {value}", t, flags=_re.MULTILINE)
        return _re.sub(r"^(source:.*)$", rf"\1\n{field}: {value}", t, count=1, flags=_re.MULTILINE)

    text = _inject_field(text, "registry_id", rid)
    text = _re.sub(r"\*\*Registry ID:\*\*.*", f"**Registry ID:** {rid}", text)

    path.write_text(text, encoding="utf-8")

    try:
        root_r = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            cwd=str(path.parent),
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if root_r.returncode == 0:
            root = root_r.stdout.strip()
            rel = str(path.relative_to(root))
            subprocess.run(
                ["git", "add", rel], cwd=root, capture_output=True, timeout=10, check=False
            )
            subprocess.run(
                [
                    "git",
                    "commit",
                    "-m",
                    f"docs(research): register stub {rid} — {path.stem}",
                ],
                cwd=root,
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
    except Exception:  # noqa: BLE001, S110 — registration commit is non-blocking
        pass  # registration succeeded; commit failure is non-blocking

    log.info("cli", msg=f"  [register] {rid} → {report_path}")
    return rid


def _background_runs_dir():
    """Return the detached research log directory under the resolved projects root."""
    from aido.aido_config import projects_root

    return projects_root() / "aido" / "runs"


def _spawn_research_detached(args: argparse.Namespace, pre_allocated_rid: str = "") -> None:
    """Re-invoke aido research in a background process with an auto-named log file.

    Prints PID and log path, then returns so the caller can exit immediately.
    """
    import shutil
    import subprocess
    import sys
    from datetime import datetime
    from pathlib import Path

    runs_dir = _background_runs_dir()
    runs_dir.mkdir(parents=True, exist_ok=True)

    report_arg = getattr(args, "report", None)
    prompt_arg = getattr(args, "prompt", "") or ""
    if report_arg:
        slug = Path(report_arg).stem
    elif prompt_arg:
        raw = "_".join(prompt_arg.split()[:5]).lower()
        slug = _re.sub(r"[^a-z0-9_-]", "", raw)[:40] or "research"
    else:
        slug = "research"

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")  # noqa: DTZ005 — filename preserves local-time convention
    logfile = runs_dir / f"{timestamp}-{slug}.log"

    aido_bin = shutil.which("aido")
    if not aido_bin:
        log.info(
            "cli",
            msg="[Error] 'aido' not found in PATH — cannot auto-detach; run with --foreground",
        )
        return

    extra = ["--registry-id", pre_allocated_rid] if pre_allocated_rid else []
    cmd = [aido_bin] + sys.argv[1:] + ["--detached"] + extra
    with open(logfile, "w") as lf:
        proc = subprocess.Popen(
            cmd,
            stdout=lf,
            stderr=lf,
            start_new_session=True,
            close_fds=True,
        )
    log.info("cli", msg=f"PID: {proc.pid} | Log: {logfile}")


# Map LangGraph node names → display labels used in _GRAPH_PLANS.
# progress() uses display labels for active_nodes; node_done() uses LangGraph names
# for completed_nodes. This map normalizes completed names to match plan steps.
_NODE_TO_DISPLAY: dict[str, str] = {
    "claude_researcher": "claude_research",
    "gemini_researcher": "gemini_research",
    "merge_findings": "synthesis",
    "craft_claude_search_prompt": "prompt_crafting",
    "craft_gemini_search_prompt": "prompt_crafting",
    "merge_search_prompts": "prompt_crafting",
    "merge_review": "merge_reviews",
    "commit_report": "commit_report",
}

# Known plan steps per graph type (used for progress display)
_GRAPH_PLANS = {
    "research": [
        "prompt_crafting",
        "claude_research + gemini_research",
        "synthesis",
        "gap_analysis",
        "claude_research + gemini_research",
        "synthesis",
        "commit_report",
    ],
    "review": [
        "focus_crafting",
        "claude_review + gemini_review",
        "merge_reviews",
        "blind_spot_analysis",
        "claude_review + gemini_review",
        "merge_reviews",
    ],
    "implement": [
        "read_jira",
        "create_branch",
        "research",
        "plan",
        "plan_approval",
        "write_tests",
        "implement",
        "simplify",
        "checks",
        "uat_approval",
        "create_pr",
        "report",
    ],
    "fix": [
        "read_jira",
        "create_fix_branch",
        "claude_diagnose + gemini_diagnose + fix_research",
        "merge_diagnoses",
        "diagnosis_approval",
        "fix_code",
        "simplify",
        "checks",
        "verify_approval",
        "create_pr",
        "report",
    ],
    "build": ["rust_build + wasm_build + web_build + python_build", "build_report"],
    "tests": ["rust_tests + python_tests + browser_tests", "test_report"],
}


def _resolve_claude_model(depth_arg: str | None) -> str:
    """Resolve depth preset to a Claude model name. Default: sonnet."""
    if depth_arg is None:
        return "sonnet"
    from aido.depth import DEPTH_SHORTCUTS, PRESETS

    name = DEPTH_SHORTCUTS.get(depth_arg, depth_arg)
    preset = PRESETS.get(name)
    if preset:
        return preset["claude"]
    return "sonnet"


class _TotalTimeoutError(Exception):
    """Raised when total run wall-clock time exceeds the configured limit."""


_NATS_PUBLISH_TIMEOUT_S = 2.0


def _reap_nats_publish_proc(proc: object) -> None:
    import signal as _signal
    import subprocess as _sp

    pid = getattr(proc, "pid", None)
    is_real_pid = isinstance(pid, int) and not isinstance(pid, bool) and pid > 0
    if is_real_pid:
        try:
            os.killpg(pid, _signal.SIGTERM)
        except OSError:
            try:
                proc.terminate()
            except OSError:
                pass
    else:
        try:
            proc.terminate()
        except OSError:
            pass
    try:
        proc.wait(timeout=0.5)
        return
    except (_sp.TimeoutExpired, OSError):
        pass
    if is_real_pid:
        try:
            os.killpg(pid, _signal.SIGKILL)
        except OSError:
            try:
                proc.kill()
            except OSError:
                pass
    else:
        try:
            proc.kill()
        except OSError:
            pass
    try:
        proc.wait(timeout=1.0)
    except (_sp.TimeoutExpired, OSError):
        pass


def _publish_nats_event(
    subject: str,
    payload: dict[str, object],
    *,
    timeout: float | None = None,
) -> None:
    """Publish a run lifecycle event via a bounded, reaped subprocess."""
    import json as _json
    import subprocess as _sp

    effective_timeout = _NATS_PUBLISH_TIMEOUT_S if timeout is None else timeout
    proc = None
    completed = False
    try:
        proc = _sp.Popen(
            ["ai", "internal", "publish", subject, _json.dumps(payload)],
            stdout=_sp.DEVNULL,
            stderr=_sp.DEVNULL,
            start_new_session=True,
        )
        proc.wait(timeout=effective_timeout)
        completed = True
    except (OSError, _sp.SubprocessError, ValueError, TypeError):
        pass
    finally:
        if proc is not None and not completed:
            _reap_nats_publish_proc(proc)


def _interrupted_gate_node(graph, config: dict) -> str:
    """The node a stopped graph is interrupted at, from its checkpoint (``unknown`` if unreadable)."""
    try:
        snapshot = graph.get_state(config)
    except Exception:  # noqa: BLE001 — a missing checkpoint only loses the gate name
        return "unknown"
    for task in getattr(snapshot, "tasks", ()) or ():
        if getattr(task, "interrupts", ()) and isinstance(getattr(task, "name", None), str):
            return task.name
    pending = getattr(snapshot, "next", ()) or ()
    if pending and isinstance(pending[0], str):
        return pending[0]
    return "unknown"


def _stream_graph(
    graph,
    initial_state: dict,
    config: dict,
    graph_type: str,
    *,
    query: str = "",
    max_loops: int = 1,
    total_timeout_s: int = 0,
    monitoring_config=None,
    resume_flags: str = "",
) -> dict:
    """Run a graph with streaming output — prints progress after each node.

    Wraps the graph run in a UsageTracker and ProgressTracker.
    If total_timeout_s > 0, aborts after that many seconds of wall-clock time.
    ``resume_flags`` (e.g. ``--stubs``) is appended to the resume hint a paused run prints.
    Returns the final state values. The run log is the active log for the whole
    run and stops being active when the run returns or raises.
    """
    thread_id = config.get("configurable", {}).get("thread_id", "unknown")
    log_path = _init_run_log(thread_id)
    log_token = _active_log.set(log_path)
    try:
        return _stream_graph_in_run_log(
            graph,
            initial_state,
            config,
            graph_type,
            log_path=log_path,
            query=query,
            max_loops=max_loops,
            total_timeout_s=total_timeout_s,
            monitoring_config=monitoring_config,
            resume_flags=resume_flags,
        )
    finally:
        _active_log.reset(log_token)


def _stream_graph_in_run_log(
    graph,
    initial_state: dict,
    config: dict,
    graph_type: str,
    *,
    log_path: str,
    query: str,
    max_loops: int,
    total_timeout_s: int,
    monitoring_config,
    resume_flags: str,
) -> dict:
    """The body of ``_stream_graph``, run while ``log_path`` is the active run log."""
    # Ignore SIGHUP so the run survives if the parent (cc session) exits.
    # SIGHUP is POSIX-only; skip on Windows.
    import signal

    if hasattr(signal, "SIGHUP"):
        signal.signal(signal.SIGHUP, signal.SIG_IGN)

    thread_id = config.get("configurable", {}).get("thread_id", "unknown")
    usage_tracker = UsageTracker()
    progress = ProgressTracker(
        graph_type=graph_type,
        thread_id=thread_id,
        query=query,
        plan=list(_GRAPH_PLANS.get(graph_type, [])),
        max_loops=max_loops,
    )
    progress._usage_tracker = usage_tracker

    run_meta = RunMetadata.load_or_create(thread_id)
    run_meta.start_session()
    log.info("cli", msg=f"  Log: {log_path}")
    if total_timeout_s > 0:
        log.info("cli", msg=f"  Total timeout: {total_timeout_s}s")
    if run_meta.pause_count > 0:
        log.info(
            "cli",
            msg=f"  Resuming (session {len(run_meta.sessions)}, {run_meta.pause_count} prior pause(s))",
        )

    # Clear any stale pause signal on fresh run or resume
    clear_pause(thread_id)
    # Double-clear: also remove after a short delay to catch race conditions
    # where the old process writes a pause signal after we clear it
    _pause_cleared_at = time.time()

    # Progress events (observability Layer 1)
    from aido.progress import ProgressEvent
    from aido.progress import write_event as _write_progress

    _write_progress(
        ProgressEvent(
            run_id=thread_id,
            graph_type=graph_type,
            event_type="run_started",
            status="started",
            metadata={"query": query[:200] if query else "", "max_loops": max_loops},
        )
    )

    _publish_nats_event(
        "aido.run.started",
        {
            "run_id": thread_id,
            "graph_type": graph_type,
            "query": query[:200] if query else "",
            "max_loops": max_loops,
            "ts": time.time(),
        },
    )

    run_start = time.time()
    result = {}
    node_count = 0
    node_start = time.time()
    timed_out = False
    paused = False
    pause_reason = ""
    gate_interrupted = False
    _prev_tokens_in = 0
    _prev_tokens_out = 0
    monitor = MonitorState() if monitoring_config and monitoring_config.enabled else None
    current_loop = 1

    # Graduated reflection — initialize triage state
    _all_reflection_changes: list = []
    _level_counts: dict = {}
    _reflection_events: list = []
    try:
        from aido.reflection import (
            AccumulatedFriction,
        )
        from aido.reflection import (
            ReflectionLevel as _ReflectionLevel,
        )
        from aido.reflection import (
            apply_l1_fixes as _apply_l1,
        )
        from aido.reflection import (
            apply_l2_analysis as _apply_l2,
        )
        from aido.reflection import (
            apply_l3_focused as _apply_l3,
        )
        from aido.reflection import (
            format_reflection_summary as _fmt_summary,
        )
        from aido.reflection import (
            run_l4_reflection as _run_l4,
        )
        from aido.reflection import (
            should_reflect as _should_reflect,
        )
        from aido.reflection import (
            triage_reflection as _triage_fn,
        )

        _accumulated = AccumulatedFriction()
        _reflection_enabled = True
        # Load reflection config for per-run caps
        try:
            import yaml as _yaml

            _refl_cfg_path = os.path.join(
                os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
                "configs",
                "reflection.yaml",
            )
            if os.path.exists(_refl_cfg_path):
                with open(_refl_cfg_path) as _f:
                    _refl_cfg = _yaml.safe_load(_f).get("reflection", {})
            else:
                _refl_cfg = {}
        except Exception:  # noqa: BLE001 — malformed optional reflection config falls back to defaults
            _refl_cfg = {}
        _max_l3 = _refl_cfg.get("levels", {}).get("l3", {}).get("max_per_run", 3)
        _max_l4 = _refl_cfg.get("levels", {}).get("l4", {}).get("max_per_run", 1)
        _max_llm = _refl_cfg.get("max_llm_reflections_per_run", 5)
    except ImportError:
        _reflection_enabled = False
    with usage_tracker, progress:
        try:
            for chunk in graph.stream(initial_state, config=config, stream_mode="updates"):
                for node_name, updates in chunk.items():
                    if not updates:
                        continue
                    # interrupt() yields __interrupt__ pseudo-nodes with tuple payloads
                    if node_name == "__interrupt__" or not isinstance(updates, dict):
                        gate_interrupted = gate_interrupted or node_name == "__interrupt__"
                        _write_progress(
                            ProgressEvent(
                                run_id=thread_id,
                                graph_type=graph_type,
                                event_type="gate_waiting",
                                node_name=result.get("_last_node", "gate"),
                                status="waiting",
                                elapsed_s=round(time.time() - run_start, 1),
                            )
                        )
                        # Surface quota_gate and scrape_miss interrupts to the user.
                        _interrupts = updates if isinstance(updates, (list, tuple)) else []
                        for _iv in _interrupts:
                            _payload = getattr(_iv, "value", _iv)
                            if not isinstance(_payload, dict):
                                continue
                            _itype = _payload.get("type", "")
                            if _itype == "quota_gate":
                                log.info(
                                    "cli",
                                    msg=f"\n  [quota-gate] {_payload.get('message', '')}",
                                )
                                log.info(
                                    "cli",
                                    msg=f"  Resume with: aido resume {thread_id} <option>  "
                                    f"  # options: wrap_up / downgrade / continue / edit_config / abort",
                                )
                            elif _itype == "scrape_miss":
                                log.info(
                                    "cli",
                                    msg=f"\n  [scrape-miss] {_payload.get('message', '')}",
                                )
                                log.info(
                                    "cli",
                                    msg=f"  Resume with: aido resume {thread_id} <option>  "
                                    f"  # options: retry_scrape / enter_manually / disable_monitoring / abort",
                                )
                        continue

                    # Record timing for the previous node
                    now = time.time()
                    if node_count > 0:
                        prev_name = result.get("_last_node", "")
                        if prev_name:
                            prev_duration = now - node_start
                            progress.node_done(prev_name, prev_duration)
                            # Emit node_completed progress event with token delta
                            _cur_in = sum(
                                b.get("input_tokens", 0)
                                for b in usage_tracker.totals.values()
                                if isinstance(b, dict)
                            )
                            _cur_out = sum(
                                b.get("output_tokens", 0)
                                for b in usage_tracker.totals.values()
                                if isinstance(b, dict)
                            )
                            _delta_in = _cur_in - _prev_tokens_in
                            _delta_out = _cur_out - _prev_tokens_out
                            _prev_tokens_in = _cur_in
                            _prev_tokens_out = _cur_out
                            _write_progress(
                                ProgressEvent(
                                    run_id=thread_id,
                                    graph_type=graph_type,
                                    event_type="node_completed",
                                    node_name=prev_name,
                                    status="completed",
                                    elapsed_s=round(now - run_start, 1),
                                    node_duration_s=round(prev_duration, 1),
                                    input_tokens=_delta_in or None,
                                    output_tokens=_delta_out or None,
                                )
                            )
                    node_start = now
                    node_count += 1

                    # Emit node_started progress event
                    _write_progress(
                        ProgressEvent(
                            run_id=thread_id,
                            graph_type=graph_type,
                            event_type="node_started",
                            node_name=node_name,
                            status="started",
                            elapsed_s=round(now - run_start, 1),
                        )
                    )

                    if total_timeout_s > 0 and node_name not in _PROTECTED_NODES:
                        elapsed = now - run_start
                        if elapsed > total_timeout_s:
                            log.info(
                                "cli",
                                msg=f"\n  [TIMEOUT] Total run exceeded {total_timeout_s}s ({elapsed:.0f}s elapsed) — aborting",
                            )
                            timed_out = True
                            raise _TotalTimeoutError()

                    # Check for pause signal after each node
                    # Ignore pause signals created before this session started (stale)
                    if is_paused(thread_id):
                        from aido.run_status_store import paused_at

                        pause_mtime = paused_at(thread_id)
                        if pause_mtime < _pause_cleared_at:
                            # Stale signal — created before this session. Clear and ignore.
                            clear_pause(thread_id)
                        else:
                            log.info(
                                "cli",
                                msg=f"\n  [PAUSED] Pause requested — stopping after {node_name}",
                            )
                            log_event(f"[pause] Graceful pause after {node_name}")
                            _write_progress(
                                ProgressEvent(
                                    run_id=thread_id,
                                    graph_type=graph_type,
                                    event_type="gate_waiting",
                                    node_name=node_name,
                                    status="paused",
                                    elapsed_s=round(time.time() - run_start, 1),
                                )
                            )
                            paused = True
                        result.update(updates)
                        result["_last_node"] = node_name
                        raise _TotalTimeoutError()

                    # Track loop transitions
                    if "current_loop" in updates:
                        current_loop = updates["current_loop"]
                        progress.set_loop(current_loop)

                    # Hot config reload — check for overrides between nodes
                    hot_overrides = load_hot_config(thread_id)
                    if hot_overrides:
                        rc = result.get("research_config") or {}
                        rc, applied = apply_hot_config(rc, hot_overrides)
                        if applied:
                            result["research_config"] = rc
                            changes = ", ".join(applied)
                            log.info("cli", msg=f"  [hot-config] Applied: {changes}")
                            log_event(f"[hot-config] Applied overrides: {changes}")

                    # Compute error status (used by triage + node output)
                    has_error = any(
                        isinstance(v, str) and v.startswith("[") and "error" in v.lower()
                        for v in updates.values()
                        if isinstance(v, str)
                    )

                    # Graduated reflection triage (L0-L4)
                    if _reflection_enabled:
                        _fallback_count = sum(
                            1 for v in updates.values() if isinstance(v, str) and "[fallback]" in v
                        )
                        _has_error = any(
                            isinstance(v, str) and v.startswith("[") and "error" in v.lower()
                            for v in updates.values()
                            if isinstance(v, str)
                        )
                        _zero_output = not any(
                            isinstance(v, str) and v
                            for k, v in updates.items()
                            if k not in ("_last_node", "current_loop", "converged", "test_mode")
                        )
                        _node_metrics = {
                            "timed_out": has_error and "timeout" in str(updates).lower(),
                            "fallback_count": _fallback_count,
                            "retries": sum(
                                1
                                for v in updates.values()
                                if isinstance(v, str) and "retrying" in v.lower()
                            ),
                            "error": _has_error,
                            "zero_output": _zero_output,
                            "capacity_handled": _fallback_count > 0
                            and not _has_error
                            and not _zero_output,
                        }
                        _reflection_events.append(
                            f"[node] {node_name}: err={_node_metrics.get('error')}, "
                            f"fb={_node_metrics.get('fallback_count')}, "
                            f"retry={_node_metrics.get('retries')}"
                        )
                        _level = _triage_fn(node_name, _node_metrics, _accumulated)
                        _level_counts[_level.value] = _level_counts.get(_level.value, 0) + 1

                        if _level >= _ReflectionLevel.L1_MICRO_FIX:
                            rc = result.get("research_config") or {}
                            _changes: list = []

                            if _level == _ReflectionLevel.L1_MICRO_FIX:
                                _changes = _apply_l1(node_name, _node_metrics, rc)
                            elif _level == _ReflectionLevel.L2_QUICK_ANALYSIS:
                                _changes = _apply_l2(node_name, _node_metrics, _accumulated, rc)
                            elif _level == _ReflectionLevel.L3_FOCUSED:
                                # L3: single haiku LLM call, respect per-run cap
                                if (
                                    _accumulated.l3_triggers < _max_l3
                                    and _accumulated.llm_reflection_count < _max_llm
                                ):
                                    try:
                                        _changes = _apply_l3(
                                            node_name,
                                            _node_metrics,
                                            _accumulated,
                                            rc,
                                            run_id=thread_id,
                                            graph_type=graph_type,
                                        )
                                    except Exception as _l3_err:  # noqa: BLE001 — L3 reflection falls back to L2
                                        log_event(f"[reflect-L3] Error: {_l3_err}")
                                        _changes = _apply_l2(
                                            node_name, _node_metrics, _accumulated, rc
                                        )
                                else:
                                    # Cap exceeded, downgrade to L2
                                    _changes = _apply_l2(node_name, _node_metrics, _accumulated, rc)
                                    _level = _ReflectionLevel.L2_QUICK_ANALYSIS
                            elif _level == _ReflectionLevel.L4_FULL:
                                # L4 during streaming: downgrade to L3 or L2
                                if (
                                    _accumulated.l3_triggers < _max_l3
                                    and _accumulated.llm_reflection_count < _max_llm
                                ):
                                    try:
                                        _changes = _apply_l3(
                                            node_name,
                                            _node_metrics,
                                            _accumulated,
                                            rc,
                                            run_id=thread_id,
                                            graph_type=graph_type,
                                        )
                                    except Exception as _l3_err:  # noqa: BLE001 — L3 reflection falls back to L2
                                        log_event(f"[reflect-L3] Error: {_l3_err}")
                                        _changes = _apply_l2(
                                            node_name, _node_metrics, _accumulated, rc
                                        )
                                else:
                                    _changes = _apply_l2(node_name, _node_metrics, _accumulated, rc)

                            if _changes:
                                result["research_config"] = rc
                                _all_reflection_changes.extend(_changes)
                            for c in _changes:
                                if c.applied:
                                    log.info(
                                        "cli",
                                        msg=f"  [reflect-L{_level.value}] Applied: "
                                        f"{c.parameter} {c.current_value}->{c.proposed_value}",
                                    )
                                    log_event(
                                        f"[reflect-L{_level.value}] {c.parameter} "
                                        f"{c.current_value}->{c.proposed_value} ({c.reason})"
                                    )
                                else:
                                    log_event(
                                        f"[reflect-L{_level.value}] Flagged: "
                                        f"{c.parameter} ({c.reason})"
                                    )
                                # Audit trail for L1/L2 (L3/L4 handle their own)
                                if _level.value <= 2:
                                    try:
                                        from aido.reflection_db import log_audit_entry

                                        log_audit_entry(thread_id, graph_type, c)
                                    except Exception:  # noqa: BLE001, S110 — audit telemetry is best-effort
                                        pass
                        if _level >= _ReflectionLevel.L1_MICRO_FIX:
                            _write_progress(
                                ProgressEvent(
                                    run_id=thread_id,
                                    graph_type=graph_type,
                                    event_type="reflection_triggered",
                                    node_name=node_name,
                                    status="completed",
                                    reflection_level=f"L{_level.value}",
                                    elapsed_s=round(time.time() - run_start, 1),
                                )
                            )
                        _accumulated.record_node(_node_metrics, _level)

                    # Build a concise status line for this node
                    status_parts = []
                    if updates.get("merged_report"):
                        status_parts.append(f"{len(updates['merged_report'])} chars")
                    if updates.get("claude_search_prompt"):
                        status_parts.append(f"prompt: {len(updates['claude_search_prompt'])} chars")
                    if updates.get("merged_review_prompt"):
                        status_parts.append(f"focus: {len(updates['merged_review_prompt'])} chars")
                    if "current_loop" in updates:
                        status_parts.append(f"→ loop {updates['current_loop']}")
                    if updates.get("merged_search_prompt"):
                        status_parts.append(
                            f"refined: {len(updates['merged_search_prompt'])} chars"
                        )
                    if updates.get("merged_report"):
                        status_parts.append(f"{len(updates['merged_report'])} chars")
                    if updates.get("report_content"):
                        status_parts.append("report updated")

                    detail = f" ({', '.join(status_parts)})" if status_parts else ""
                    icon = "✗" if has_error else "✓"
                    node_elapsed = time.time() - node_start
                    log.info("cli", msg=f"  [{node_count}] {node_name} {icon}{detail}")
                    log_event(f"[node] {node_name} completed in {node_elapsed:.1f}s{detail}")

                    # Emit node_failed event if error detected
                    if has_error:
                        _err_msgs = [
                            str(v)[:200]
                            for v in updates.values()
                            if isinstance(v, str) and v.startswith("[") and "error" in v.lower()
                        ]
                        _write_progress(
                            ProgressEvent(
                                run_id=thread_id,
                                graph_type=graph_type,
                                event_type="node_failed",
                                node_name=node_name,
                                status="failed",
                                elapsed_s=round(time.time() - run_start, 1),
                                node_duration_s=round(node_elapsed, 1),
                                error="; ".join(_err_msgs) if _err_msgs else "unknown error",
                            )
                        )

                    result.update(updates)
                    result["_last_node"] = node_name

                    # Built-in monitoring check
                    if monitor and node_count % monitoring_config.interval_nodes == 0:
                        node_had_content = any(
                            isinstance(v, str) and v
                            for k, v in updates.items()
                            if k not in ("_last_node", "current_loop", "converged", "test_mode")
                        )
                        monitor_msgs = monitor.check(
                            elapsed_s=time.time() - run_start,
                            total_timeout_s=total_timeout_s,
                            node_name=node_name,
                            node_elapsed_s=node_elapsed,
                            current_loop=current_loop,
                            max_loops=max_loops,
                            usage_tracker=usage_tracker,
                            config=monitoring_config,
                            node_had_content=node_had_content,
                        )
                        for msg in monitor_msgs:
                            log_event(f"[monitor] {msg}")

                    # Periodic quota refresh — clear circuit breaker for recovered families
                    if (
                        monitoring_config
                        and monitoring_config.quota_refresh_interval_nodes > 0
                        and node_count % monitoring_config.quota_refresh_interval_nodes == 0
                    ):
                        try:
                            from aido.quota_api import (
                                FAMILY_3X,
                                fetch_quota,
                                is_family_available,
                            )
                            from aido.quota_tracker import cli_quota_tracker as _qt

                            snap = fetch_quota(timeout_s=5)
                            if (
                                not snap.error
                                and is_family_available(snap, FAMILY_3X)
                                and _qt.is_exhausted(FAMILY_3X)
                            ):
                                _qt.pre_seed(FAMILY_3X, exhausted=False)
                                log_event(
                                    f"[quota] {FAMILY_3X} recovered — circuit breaker cleared"
                                )
                        except Exception:  # noqa: BLE001, S110 — quota refresh is best-effort
                            pass  # quota refresh is best-effort

        except _TotalTimeoutError:
            pass  # Already printed timeout/pause message above

        except Exception as _exc:
            from aido.research.quota_monitor import QuotaAbortError as _QuotaAbortError

            if isinstance(_exc, _QuotaAbortError):
                last_node = result.get("_last_node", "unknown")
                log.info(
                    "cli",
                    msg=f"\n  [quota-abort] Run aborted at quota gate (node: {last_node}).",
                )
                log.info(
                    "cli",
                    msg=f"  Checkpoint saved. Resume with: aido resume {thread_id} continue",
                )
                log_event(f"[quota-abort] User aborted at quota gate — node={last_node}")
                paused = True
            else:
                raise

        if gate_interrupted and not paused:
            gate_node = _interrupted_gate_node(graph, config)
            log_event(f"[gate] Waiting for a decision at {gate_node}")
            paused = True
            pause_reason = f"gate:{gate_node}"

        # Safety net: if synthesis produced a report but commit never ran, commit now.
        # This handles the case where the graph stream ends between synthesis and
        # the commit node (observed when LangGraph drops routing without explicit path maps).
        _committed_nodes = {"commit_report", "commit_report_node", "write_to_jira"}
        last_node = result.get("_last_node", "")
        has_report = bool(result.get("report_content") or result.get("merged_report"))
        commit_ran = last_node in _committed_nodes
        # report_path is in initial_state (not node outputs), so check both result
        # and the graph's persisted state for it. On the --replay path, initial_state
        # is a langgraph Command(resume=<saved state dict>), not a plain dict —
        # extract report_path from the resume payload in that case.
        if isinstance(initial_state, dict):
            _init_report_path = initial_state.get("report_path", "")
        else:
            _resume_payload = getattr(initial_state, "resume", None)
            _init_report_path = (
                _resume_payload.get("report_path", "") if isinstance(_resume_payload, dict) else ""
            )
        report_path = result.get("report_path") or _init_report_path
        if graph_type == "research" and has_report and report_path and not commit_ran:
            try:
                from aido.nodes import commit_report_node

                log_event(
                    f"[safety] Last node was '{last_node}' — commit didn't run. Committing now."
                )
                log.info(
                    "cli",
                    msg=f"  [safety] Commit didn't run (last node: {last_node}). Committing report...",
                )
                # initial_state as base (has report_path, config, etc.), result as overlay
                safety_state = {**initial_state, **result, "report_path": report_path}
                commit_report_node(safety_state)
            except Exception as e:  # noqa: BLE001 — safety fallback failure is reported to the event log
                log_event(f"[safety] Commit fallback failed: {e}")

        # Mark the final node as done
        if result.get("_last_node"):
            progress.node_done(result["_last_node"], time.time() - node_start)

        # Terminal L4 reflection gate: if notable friction but L4 never fired
        if _reflection_enabled and not paused:
            try:
                if _should_reflect(_accumulated) and _accumulated.l4_triggers < _max_l4:
                    from aido.reflection import RunMetrics as _RM

                    _run_m = _RM(
                        run_id=thread_id,
                        graph_type=graph_type,
                        total_duration_s=time.time() - run_start,
                        retry_count=_accumulated.total_retries,
                        fallback_triggers=_accumulated.total_fallbacks,
                    )
                    rc = result.get("research_config") or {}
                    try:
                        _l4_changes = _run_l4(
                            _run_m,
                            rc,
                            _reflection_events,
                            graph_type,
                            run_id=thread_id,
                        )
                        if _l4_changes:
                            result["research_config"] = rc
                            _all_reflection_changes.extend(_l4_changes)
                            for c in _l4_changes:
                                label = "Applied" if c.applied else "Flagged"
                                log_event(
                                    f"[reflect-L4-terminal] {label}: {c.parameter} ({c.reason})"
                                )
                    except Exception as _l4_err:  # noqa: BLE001 — terminal reflection failure is reported
                        log_event(f"[reflect-L4-terminal] Error: {_l4_err}")
            except Exception:  # noqa: BLE001, S110 — terminal reflection is optional
                pass

        halt_reason = result.get("halt_reason") or ""
        if halt_reason:
            progress.fail(halt_reason)

        if paused:
            _final_status = "paused"
        elif timed_out:
            _final_status = "timed_out"
        elif halt_reason:
            _final_status = "failed"
        else:
            _final_status = "completed"
        progress.finish(_final_status)

    _write_progress(
        ProgressEvent(
            run_id=thread_id,
            graph_type=graph_type,
            event_type="run_completed",
            status=_final_status,
            elapsed_s=round(time.time() - run_start, 1),
            metadata={
                "node_count": node_count,
                **({"pause_reason": pause_reason} if pause_reason else {}),
            },
        )
    )

    _cost_summary = usage_tracker.summary() if usage_tracker else ""
    _publish_nats_event(
        "aido.run.completed",
        {
            "run_id": thread_id,
            "graph_type": graph_type,
            "status": _final_status,
            "pause_reason": pause_reason,
            "elapsed_s": round(time.time() - run_start, 1),
            "node_count": node_count,
            "cost_summary": _cost_summary,
            "ts": time.time(),
        },
    )

    # End session and save run metadata
    run_meta.end_session(usage_tracker=usage_tracker, paused=paused)

    # Print usage summary for every graph run
    summary = usage_tracker.summary()
    if summary.strip() != "No usage data captured":
        log.info("cli", msg=f"\n--- Token Usage ({graph_type}) ---")
        log.info("cli", msg=summary)
        log.info("cli", msg=f"  Log: {log_path}")
        log.info("cli", msg="")

    # Print run metadata timing summary
    time_summary = run_meta.summary()
    if time_summary:
        log.info("cli", msg="--- Timing ---")
        log.info("cli", msg=time_summary)
        log.info("cli", msg="")

    # Print reflection summary
    if _reflection_enabled and _all_reflection_changes:
        try:
            refl_summary = _fmt_summary(_all_reflection_changes, _accumulated, _level_counts)
            if refl_summary:
                log.info("cli", msg=refl_summary)
        except Exception:  # noqa: BLE001, S110 — reflection summary is optional
            pass

    if paused and not gate_interrupted:
        flags = f" {resume_flags}" if resume_flags else ""
        log.info(
            "cli",
            msg=f"Resume with: aido resume {thread_id} continue --type {graph_type}{flags}",
        )

    result["_usage_tracker"] = usage_tracker
    result["_run_meta"] = run_meta
    result.pop("_last_node", None)
    return result


def _preflight_quota_check() -> None:
    """Pre-flight: check Gemini CLI quota and pre-seed circuit breaker.

    Best-effort — never blocks the run on failure.

    Skipped on the metered API profile, which does not use Gemini CLI.
    The quota read covers the subscription login only.
    """
    from aido.aido_config import METERED_PROFILE
    from aido.machine_profile import detect_profile

    if detect_profile() == METERED_PROFILE:
        log.debug("quota_preflight_skipped", reason="metered API profile")
        return

    from aido.quota_api import (
        FAMILY_3X,
        fetch_quota,
        is_family_available,
    )
    from aido.quota_tracker import cli_quota_tracker

    try:
        snapshot = fetch_quota(timeout_s=5)
    except Exception:  # noqa: BLE001 — quota probing is best-effort
        return

    if snapshot.error:
        log.info("cli", msg=f"  [quota] Pre-flight check failed: {snapshot.error}")
        return

    available = is_family_available(snapshot, FAMILY_3X)
    cli_quota_tracker.pre_seed(FAMILY_3X, exhausted=not available)
    if not available:
        log.info("cli", msg=f"  [quota] {FAMILY_3X} models exhausted — circuit breaker pre-seeded")

    for b in sorted(snapshot.buckets, key=lambda x: x.model_id):
        pct = f"{b.remaining_fraction * 100:.0f}%"
        log.info("cli", msg=f"  [quota] {b.model_id}: {pct}")


def _load_graph_config(args) -> dict:
    """Load GraphConfig from --config flag if provided, else return empty dict."""
    config_path = getattr(args, "config", None)
    if not config_path:
        return {}
    from aido.graph_config import GraphConfig

    cfg = GraphConfig.from_yaml(config_path)
    log.info("cli", msg=f"Config: {config_path}")
    return cfg.to_dict()


def _load_api_key_from_keychain():
    """Try to load GEMINI_API_KEY from available secret stores.

    direnv doesn't run in background shells or subprocesses, so keys set via
    .envrc may not be available. Attempts in order:
      1. Doppler, when both DOPPLER_PROJECT and DOPPLER_CONFIG are configured.
         The corresponding keys in .aido/config.yaml can supply either setting.
      2. macOS Keychain (Mac only) — last-resort fallback if Doppler unavailable
    """
    import subprocess

    from aido.aido_config import load_doppler_config, load_doppler_project

    doppler_project = load_doppler_project()
    doppler_config = load_doppler_config() if doppler_project else None
    if not (doppler_project and doppler_config):
        log.debug("cli", msg="Doppler lookup is not configured.")

    for env_var in ("GEMINI_API_KEY",):
        if os.environ.get(env_var):
            continue

        # Try Doppler first when an explicit project and config identify the secret source.
        # Falls back to Keychain on Mac if Doppler is unavailable (e.g. offline).
        loaded = False
        if doppler_project and doppler_config:
            try:
                result = subprocess.run(
                    [
                        "doppler",
                        "secrets",
                        "get",
                        env_var,
                        "--project",
                        doppler_project,
                        "--config",
                        doppler_config,
                        "--plain",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=10,
                    check=False,
                )
                if result.returncode == 0 and result.stdout.strip():
                    os.environ[env_var] = result.stdout.strip()
                    loaded = True
            except (OSError, subprocess.TimeoutExpired):
                pass

        if not loaded and sys.platform == "darwin":
            # Keychain fallback — may be stale if key was rotated in Doppler
            try:
                result = subprocess.run(
                    ["security", "find-generic-password", "-s", env_var, "-w"],
                    capture_output=True,
                    text=True,
                    timeout=5,
                    check=False,
                )
                if result.returncode == 0 and result.stdout.strip():
                    os.environ[env_var] = result.stdout.strip()
            except (OSError, subprocess.TimeoutExpired):
                pass


def _check_gemini_api(validate: bool = False):
    """Ensure Gemini REST API fallback is available. Tries Doppler/Keychain if env is empty.

    Args:
        validate: If True, make a live API call to verify the key works.

    Returns True if API is available, False otherwise.
    """
    _load_api_key_from_keychain()

    from aido.cli_backends import check_gemini_api

    available, msg = check_gemini_api(validate=validate)
    if not available:
        log.info("cli", msg=f"  [FAIL] Gemini REST API unavailable: {msg}")
        log.info(
            "cli",
            msg="         Set GEMINI_API_KEY in the environment, or set "
            "DOPPLER_PROJECT and DOPPLER_CONFIG in the environment "
            "(or doppler_project and doppler_config in .aido/config.yaml).\n",
        )
    else:
        log.info("cli", msg=f"  Gemini REST API: {msg}\n")
    return available


def cmd_research(args: argparse.Namespace) -> None:
    """Run the research graph with dual-strategist prompting, gap analysis, and citations."""
    smoke_mode = getattr(args, "smoke", False) or os.environ.get("AIDO_SMOKE", "") == "1"

    if not smoke_mode:
        from aido.tracking.model_currency import emit_currency_info

        emit_currency_info()

    if smoke_mode:
        _print_smoke_banner("aido research")
        stub_path = getattr(args, "stub", None)
        if stub_path:
            from aido.graphs_guided_research import GuidedResearchState, run_research_phase_node

            state: GuidedResearchState = {
                "template_text": "",
                "registry_id": "smoke-R-0",
                "role_identity": "smoke-test researcher",
                "research_questions": "Smoke test research questions.",
                "model_tier": "flash",
                "output_path": stub_path,
                "prompt_text": "[SMOKE] Research prompt.",
                "confirmed": True,
                "stub_path": stub_path,
                "smoke_mode": True,
                "research_result": "",
                "research_complete": False,
                "messages": [],
            }
            result = run_research_phase_node(state)
            log.info(
                "cli",
                msg=f"  [smoke] Research complete: {result.get('research_complete')} — stub: {stub_path}",
            )
        else:
            log.info(
                "cli", msg="  [smoke] No --stub provided; pass --stub <path> to fill sections."
            )
        return

    # --register-only: register the stub in DB and write R-N, then exit
    if getattr(args, "register_only", False):
        _report_only = getattr(args, "report", None)
        if not _report_only:
            log.info("cli", msg="[Error] --register-only requires --report <stub-path>")
            return
        _proj = os.environ.get("AIDO_PROJECT", "aido")
        _rid = _register_stub_if_needed(_report_only, _proj)
        log.info(
            "cli", msg=f"  Registered: {_rid}" if _rid else "  Already registered or not a stub."
        )
        return

    # Auto-detach to background unless already running detached or caller opted into foreground
    if not getattr(args, "detached", False) and not getattr(args, "foreground", False):
        _pre_rid = ""
        _report_for_reg = getattr(args, "report", None)
        if _report_for_reg:
            _proj = os.environ.get("AIDO_PROJECT", "aido")
            _pre_rid = _register_stub_if_needed(_report_for_reg, _proj)
        _spawn_research_detached(args, pre_allocated_rid=_pre_rid)
        return

    log.info("cli", msg="🔬 Research\n")

    _auto_prune_if_needed()

    from aido.depth import DEPTH_CONFIG_MAP, build_research_params
    from aido.graphs_research import build_research_graph
    from aido.research_config import ResearchConfig, load_research_config

    # Validate: query is required unless --refine is used or --report points to a stub doc
    refine_flag = getattr(args, "refine", False)
    _report_arg = getattr(args, "report", None)
    if not args.prompt and not refine_flag:
        stub_prompt = _extract_stub_prompt(_report_arg) if _report_arg else None
        if stub_prompt:
            args.prompt = stub_prompt
            log.info("cli", msg=f"Loaded prompt from stub: {_report_arg}")
        else:
            log.info("cli", msg='[Error] Query is required. Usage: aido research "topic"')
            log.info(
                "cli",
                msg="  Or point --report at a stub doc (status: stub + Appendix: Research Prompt)",
            )
            return

    depth = getattr(args, "depth", None)
    custom = getattr(args, "custom", None)
    mode_override = getattr(args, "mode", None)
    thinking = getattr(args, "thinking", None)
    params = build_research_params(
        args.prompt or "refine", depth=depth, custom=custom, thinking=thinking
    )

    # Load config: explicit --config path > AIDO_RESEARCH_CONFIG env var > profile auto-selection
    from aido.depth import DEPTH_PROFILE_CONFIG_MAP
    from aido.machine_profile import announce_profile, resolve_profile

    config_file_override = getattr(args, "config", None) or os.environ.get("AIDO_RESEARCH_CONFIG")
    depth_key = params.get("depth", DEPTH_NORMAL)
    if config_file_override:
        config_file = config_file_override
    else:
        profile_flag = getattr(args, "profile", None)
        profile = resolve_profile(profile_flag, depth_key)
        config_file = DEPTH_PROFILE_CONFIG_MAP.get((depth_key, profile)) or DEPTH_CONFIG_MAP.get(
            depth_key
        )
        announce_profile(profile, config_file)
    if config_file:
        research_cfg = load_research_config(config_file)
    else:
        research_cfg = ResearchConfig()
    if mode_override:
        research_cfg.mode = mode_override

    # Solo mode (no Gemini): skip ai-cli-utils and Gemini API preflight entirely.
    if research_cfg.mode != MODE_SOLO:
        from aido.go_graph import PreflightError, check_ai_cli_config

        try:
            check_ai_cli_config()
        except PreflightError as e:
            log.error("cli_error", msg=f"[Error] {e}")
            raise SystemExit(1) from None

        if not _check_gemini_api(validate=True):
            log.info("cli", msg="[Error] Research requires Gemini REST API fallback. Aborting.")
            return

    # Apply CLI overrides
    citations = getattr(args, "citations", None)
    if citations:
        research_cfg.prompt_style.citation_mode = citations
    if getattr(args, "raw", False):
        research_cfg.prompt_style.craft_prompt = "none"
    prompt_pre_approved = getattr(args, "approved", False)

    from aido.depth import (
        THINKING_TIMEOUT_MINIMUMS,
        build_researcher_chain,
        build_search_chain,
        validate_gemini_model,
    )

    thinking_level = params.get("thinking")
    if thinking_level and thinking_level in THINKING_TIMEOUT_MINIMUMS:
        min_timeout = THINKING_TIMEOUT_MINIMUMS[thinking_level]
        if research_cfg.timeouts.gemini_call_s < min_timeout:
            log.info(
                "cli",
                msg=f"  [config] Bumping gemini_call_s {research_cfg.timeouts.gemini_call_s}s → {min_timeout}s "
                f"({thinking_level} thinking requires ≥{min_timeout}s)",
            )
            research_cfg.timeouts.gemini_call_s = min_timeout

    if research_cfg.mode != MODE_SOLO and "gemini" in params:
        validate_gemini_model(params["gemini"])

    # When --config is explicit, respect the YAML's model lists (locked configs).
    # Otherwise, apply graduated chains from depth presets.
    if not config_file_override and "claude" in params:
        research_cfg.claude_researcher.search_prompt_model = [params["claude"]]
        research_cfg.claude_researcher.analysis_model = [params["claude"]]
        research_cfg.claude_researcher.compile_model = [params["claude"]]
        depth_key = params.get("depth", DEPTH_NORMAL)
        research_cfg.claude_researcher.search_model = build_search_chain(depth_key)
        if research_cfg.mode == MODE_DUAL and "gemini" in params:
            research_cfg.gemini_researcher.model = build_researcher_chain(depth_key)

    # Apply Claude effort overrides:
    # --claude-effort overrides all per-node effort levels
    # --thinking also applies to Claude if --claude-effort not specified
    claude_effort_override = getattr(args, "claude_effort", None)
    effort_level = claude_effort_override or (
        thinking_level if thinking_level and thinking_level != "minimal" else None
    )
    if effort_level:
        from dataclasses import fields as _dc_fields

        for f in _dc_fields(research_cfg.claude_thinking):
            setattr(research_cfg.claude_thinking, f.name, effort_level)

    # Apply --craft override
    craft_override = getattr(args, "craft", None)
    if craft_override:
        research_cfg.prompt_style.craft_prompt = craft_override

    jira_key = getattr(args, "jira", None) or ""
    # When --config is explicit, prefer YAML's max_loops and depth over auto-detected values
    if config_file_override:
        loops = getattr(args, "loops", None) or research_cfg.max_loops or params.get("rounds", 1)
        if research_cfg.depth:
            params["depth"] = research_cfg.depth
    else:
        loops = getattr(args, "loops", None) or params.get("rounds", 1)
    report_path = getattr(args, "report", None)

    cfg_dict = research_cfg.to_dict()
    cfg_dict["_config_path"] = f"v2:depth:{params['depth']}({params['source']})"

    # Handle --refine mode
    refine_mode = getattr(args, "refine", False)
    output_path = getattr(args, "output", None)

    # Handle --claims-file: parse citation validation JSON into structured gap list
    claims_to_resolve: list = []
    claims_file = getattr(args, "claims_file", None)
    if claims_file:
        import json as _json

        try:
            with open(claims_file, encoding="utf-8") as _f:
                _data = _json.load(_f)
            _skip = {"PASS", "DEAD"}
            if "docs" in _data:
                # DocReport format: {docs: [{citations: [{id, verdict, claim, notes}]}]}
                for _doc in _data.get("docs", []):
                    for _c in _doc.get("citations", []):
                        if _c.get("verdict", "FAIL") not in _skip:
                            claims_to_resolve.append(
                                {
                                    "ref": _c.get("id") or _c.get("raw", ""),
                                    "verdict": _c.get("verdict", "FAIL"),
                                    "claim": _c.get("claim", ""),
                                    "notes": _c.get("notes", []),
                                }
                            )
            elif "citations" in _data:
                # Simplified citation_report format: {citations: [{ref, status, note}]}
                for _c in _data.get("citations", []):
                    if _c.get("status", "FAIL") not in _skip:
                        claims_to_resolve.append(
                            {
                                "ref": _c.get("ref", ""),
                                "verdict": _c.get("status", "FAIL"),
                                "claim": "",
                                "notes": [_c.get("note", "")] if _c.get("note") else [],
                            }
                        )
            log.info(
                "cli",
                msg=f"  [claims-file] Loaded {len(claims_to_resolve)} non-PASS citations from {claims_file}",
            )
        except Exception as _exc:  # noqa: BLE001 — invalid user claims input is reported and rejected
            log.info("cli", msg=f"[Error] Failed to parse --claims-file {claims_file}: {_exc}")
            return

    if refine_mode and not report_path:
        log.info(
            "cli",
            msg="[Error] --refine requires --report <path> to specify which report to refine.",
        )
        return
    if output_path and not refine_mode:
        log.info(
            "cli",
            msg="[Error] --output requires --refine (use --report for explicit output path on new research).",
        )
        return

    # Load existing report if provided
    report_content = ""
    if report_path:
        try:
            with open(report_path) as f:
                report_content = f.read()
            if refine_mode:
                log.info("cli", msg=f"Refining report: {report_path} ({len(report_content)} chars)")
                if args.prompt:
                    log.info("cli", msg=f"Steering: {args.prompt}")
                else:
                    log.info("cli", msg="Mode: auto-analyze gaps")
            elif _re.search(r"^status:\s*stub", report_content, _re.MULTILINE):
                # Stub doc — don't pass stub YAML as prior report content
                report_content = ""
                log.info("cli", msg=f"Output report: {report_path} (stub → will be overwritten)")
            else:
                log.info("cli", msg=f"Loaded report: {report_path} ({len(report_content)} chars)")
        except FileNotFoundError:
            if refine_mode:
                log.info("cli", msg=f"[Error] Report not found: {report_path}")
                return
            # Non-refine: --report sets the output path; file doesn't need to exist yet
            log.info("cli", msg=f"Output report: {report_path}")
    else:
        # Auto-generate output path from query slug
        slug = _query_to_slug(args.prompt)
        # TASK-0 guard: refuse silent "." fallback that would write into the
        # caller's cwd (pytest → aido worktree). Production CLI entrypoints
        # set AIDO_PROJECT_ROOT before reaching this code path.
        _aido_root = os.environ.get("AIDO_PROJECT_ROOT")
        if not _aido_root:
            raise RuntimeError(
                "AIDO_PROJECT_ROOT is not set. Refusing to default to '.' "
                "(TASK-0 guard; silent fallback would write docs into the caller's repo)."
            )
        report_path = os.path.join(
            _aido_root,
            "docs",
            "research",
            f"{slug}.md",
        )
        # Collision detection: if file exists and not refining, auto-suffix
        if os.path.exists(report_path):
            base, ext = os.path.splitext(report_path)
            n = 2
            while os.path.exists(f"{base}-{n}{ext}"):
                n += 1
            new_path = f"{base}-{n}{ext}"
            size = os.path.getsize(report_path)
            log.info("cli", msg=f"  [path] {report_path} exists ({size:,} bytes)")
            log.info("cli", msg=f"  [path] Writing to: {new_path}")
            log.info("cli", msg=f"  [path] Use --refine --report {report_path} to extend existing")
            report_path = new_path
        log.info("cli", msg=f"Output report: {report_path}")

    # Determine final output path (--output overrides for refine mode)
    if output_path:
        final_output_path = output_path
        log.info("cli", msg=f"Output override: {final_output_path}")
    else:
        final_output_path = report_path

    # Pre-flight: a pre-existing report doc MUST carry aido region markers, since
    # commit_report writes via write_region (which hard-blocks on marker-less
    # docs). Fail fast here — before the expensive research run — instead of
    # crashing at commit_report after all the work is done with the synthesis
    # trapped in the checkpoint. A non-existent/empty target is fine (the flow
    # creates a markered doc). Detection is shared with write_region.
    from aido.doc_contract.exceptions import RegionMarkersAbsent
    from aido.doc_contract.region_writer import ensure_report_markers_or_raise

    try:
        ensure_report_markers_or_raise(final_output_path)
    except RegionMarkersAbsent as exc:
        log.info("cli", msg=f"[Error] {exc}")
        return

    thread_id = str(uuid.uuid4())[:8]
    config = {"configurable": {"thread_id": thread_id}}
    register_run(thread_id, "research", args.prompt)

    # Display config summary
    log.info("cli", msg=f"Depth: {params['depth']} (source: {params['source']})")
    log.info("cli", msg=f"Mode: {research_cfg.mode}")
    log.info("cli", msg=f"Claude model: {params.get('claude', 'N/A (quick graph)')}")
    log.info(
        "cli",
        msg=f"Claude search model chain: {' → '.join(research_cfg.claude_researcher.search_model)}",
    )
    if research_cfg.mode == MODE_DUAL:
        log.info(
            "cli",
            msg=f"Gemini researcher chain (dual mode): {' → '.join(research_cfg.gemini_researcher.model)}",
        )
        if "thinking" in params:
            log.info("cli", msg=f"Gemini thinking (dual mode): {params['thinking']}")
    ct = research_cfg.claude_thinking
    effort_summary = f"synthesis={ct.synthesis}, researcher={ct.researcher}, gap={ct.gap_analysis}, simple={ct.craft_prompt}"
    log.info("cli", msg=f"Claude effort: {effort_summary}")
    log.info("cli", msg=f"Craft prompt: {research_cfg.prompt_style.craft_prompt}")
    log.info("cli", msg=f"Citations: {research_cfg.prompt_style.citation_mode}")
    log.info("cli", msg=f"Synthesis cap: {research_cfg.synthesis.input_cap or 'none'}")
    log.info("cli", msg=f"Rounds: {loops}")
    log.info("cli", msg=f"Thread ID: {thread_id}")
    if refine_mode:
        log.info("cli", msg="Report mode: refine existing")
    elif report_content:
        log.info("cli", msg="Report mode: extend existing")
    else:
        log.info("cli", msg="Report mode: new research")
    log.info("cli", msg="")

    test_mode = getattr(args, "test", False)
    if test_mode:
        log.info("cli", msg="Test mode: ON — will pause after every node for inspection")
        log.info("cli", msg="")

    if getattr(args, "no_monitor", False):
        research_cfg.monitoring.enabled = False

    # Pre-flight quota check: seed circuit breaker from actual quota data
    _preflight_quota_check()

    graph = build_research_graph()

    result = _stream_graph(
        graph,
        {
            "research_prompt": args.prompt,
            "jira_key": jira_key,
            "report_content": report_content,
            "report_path": final_output_path,
            "refine_mode": refine_mode,
            "claims_to_resolve": claims_to_resolve,
            "max_loops": loops,
            "current_loop": 1,
            "prompt_pre_approved": prompt_pre_approved,
            "depth": params["depth"],
            "research_config": cfg_dict,
            "run_start_time": time.time(),
            "total_timeout_s": research_cfg.timeouts.total_run_s,
            "run_stats": {},
            "test_mode": test_mode,
            "registry_id": getattr(args, "registry_id", "") or "",
            "skip_nodes": list(getattr(args, "skip", []) or []),
            "messages": [],
        },
        config,
        "research",
        query=args.prompt,
        max_loops=loops,
        total_timeout_s=research_cfg.timeouts.total_run_s,
        monitoring_config=research_cfg.monitoring,
    )

    # Check if interrupted (test mode or other)
    state = graph.get_state(config)
    if state.next:
        interrupted_node = state.next[0]
        values = state.values

        if values.get("test_mode"):
            log.info("cli", msg="")
            log.info("cli", msg="=" * 80)
            log.info("cli", msg=f"TEST MODE — paused after: {interrupted_node}")
            log.info("cli", msg="=" * 80)
            log.info("cli", msg="")
            for key in (
                "claude_search_prompt",
                "claude_findings",
                "gemini_findings",
                "merged_report",
                "merged_search_prompt",
                "report_content",
            ):
                val = values.get(key, "")
                if val:
                    log.info("cli", msg=f"  {key}: {len(val)} chars")
            loop = values.get("current_loop", 1)
            max_loops = values.get("max_loops", 1)
            log.info("cli", msg=f"  loop: {loop}/{max_loops}")
            stats = values.get("run_stats", {})
            if stats:
                log.info("cli", msg=f"  run_stats: {list(stats.keys())}")
            log.info("cli", msg="")
            log.info("cli", msg=f"Resume:  aido resume {thread_id} continue --type research-v2")
            log.info("cli", msg="Abort:   (just don't resume)")
        else:
            log.info("cli", msg=f"\n[Interrupted at: {interrupted_node}]")
            log.info("cli", msg=f"Resume: aido resume {thread_id} continue --type research-v2")
    else:
        log.info("cli", msg="\n" + "=" * 80)
        log.info("cli", msg="RESEARCH SYNTHESIS")
        log.info("cli", msg="=" * 80)
        log.info(
            "cli",
            msg=result.get(
                "merged_report",
                "Solo mode -- Claude compiled directly (no cross-researcher merge needed)",
            ),
        )

        if jira_key:
            if result.get("jira_success"):
                log.info("cli", msg=f"\nFindings appended to {jira_key} description.")
            else:
                log.info(
                    "cli",
                    msg=f"\n[Warning] Failed to update {jira_key} description. Add manually.",
                )


def cmd_review(args: argparse.Namespace) -> None:
    """Run the review graph with focus crafting and iterative loops."""
    _preflight_quota_check()
    from aido.graphs import build_review_graph

    jira_key = getattr(args, "jira", None) or ""
    loops = getattr(args, "loops", 1)
    depth = getattr(args, "depth", None)
    claude_model = _resolve_claude_model(depth)
    graph_config = _load_graph_config(args)
    graph = build_review_graph()

    thread_id = str(uuid.uuid4())[:8]
    config = {"configurable": {"thread_id": thread_id}}
    register_run(thread_id, "review", getattr(args, "query", ""))

    log.info("cli", msg=f"Review loops: {loops}")
    if depth:
        log.info("cli", msg=f"Depth: {depth} (Claude model: {claude_model})")
    log.info("cli", msg=f"Thread ID: {thread_id}")
    log.info("cli", msg="")

    result = _stream_graph(
        graph,
        {
            "focus": args.query or "",
            "jira_key": jira_key,
            "claude_model": claude_model,
            "graph_config": graph_config,
            "diff": "",
            "max_loops": loops,
            "current_loop": 1,
            "messages": [],
        },
        config,
        "review",
        query=args.query or "code review",
        max_loops=loops,
    )

    log.info("cli", msg="\n" + "=" * 80)
    log.info("cli", msg="UNIFIED CODE REVIEW")
    log.info("cli", msg="=" * 80)
    log.info("cli", msg=result.get("merged_report", "(no review produced)"))

    if jira_key:
        log.info("cli", msg=f"\nReview posted to {jira_key}.")

    # Print resume instructions if graph didn't complete
    state = graph.get_state(config)
    if state.next:
        log.info("cli", msg=f"\n[Interrupted at: {state.next[0]}]")
        log.info("cli", msg=f"Resume: aido resume {thread_id} continue --type review")


def cmd_build(args: argparse.Namespace) -> None:
    """Run the build graph."""
    from aido.graphs import build_build_graph

    graph = build_build_graph()
    result = graph.invoke(
        {
            "target": args.target or "all",
            "messages": [],
        }
    )

    log.info("cli", msg="\n" + "=" * 80)
    log.info("cli", msg="BUILD REPORT")
    log.info("cli", msg="=" * 80)
    log.info("cli", msg=result.get("report", "(no build report produced)"))


def cmd_test_suite(args: argparse.Namespace) -> None:
    """Run the test graph."""
    from aido.graphs import build_test_graph

    jira_key = getattr(args, "jira", None) or ""
    graph = build_test_graph()
    result = graph.invoke(
        {
            "target": args.target or "all",
            "jira_key": jira_key,
            "messages": [],
        }
    )

    log.info("cli", msg="\n" + "=" * 80)
    log.info("cli", msg="TEST REPORT")
    log.info("cli", msg="=" * 80)
    log.info("cli", msg=result.get("report", "(no test report produced)"))

    if jira_key:
        log.info("cli", msg=f"\nTest results posted to {jira_key}.")


def cmd_fix(args: argparse.Namespace) -> None:
    """Run the fix graph with parallel diagnosis and human gates."""
    _preflight_quota_check()
    from aido.graphs import build_fix_graph

    depth = getattr(args, "depth", None)
    claude_model = _resolve_claude_model(depth)
    graph_config = _load_graph_config(args)
    graph = build_fix_graph()
    thread_id = str(uuid.uuid4())[:8]
    config = {"configurable": {"thread_id": thread_id}}
    register_run(thread_id, "fix", getattr(args, "bug", ""))

    log.info("cli", msg=f"Starting fix workflow (thread: {thread_id})")
    log.info("cli", msg=f"Jira: {args.jira}")
    log.info("cli", msg=f"Bug: {args.bug}")
    if depth:
        log.info("cli", msg=f"Depth: {depth} (Claude model: {claude_model})")
    log.info("cli", msg="")

    result = _stream_graph(
        graph,
        {
            "bug_description": args.bug,
            "jira_key": args.jira,
            "claude_model": claude_model,
            "graph_config": graph_config,
            "messages": [],
        },
        config,
        "fix",
        query=args.bug,
    )

    _handle_fix_interrupt(graph, result, config)


def _handle_fix_interrupt(graph, result, config):
    """Check fix graph state and print output for interrupts or completion."""
    state = graph.get_state(config)

    if state.next:
        interrupted_node = state.next[0] if state.next else "unknown"
        values = state.values
        thread_id = config["configurable"]["thread_id"]

        if interrupted_node == "diagnosis_approval":
            log.info("cli", msg="=" * 80)
            log.info("cli", msg="DIAGNOSIS REVIEW REQUIRED")
            log.info("cli", msg="=" * 80)
            log.info("cli", msg="")
            log.info("cli", msg=values.get("diagnosis", "(no diagnosis)"))
            log.info("cli", msg="")
            log.info("cli", msg="-" * 80)
            log.info("cli", msg=f"Thread ID: {thread_id}")
            log.info("cli", msg="")
            log.info(
                "cli",
                msg=" ".join(str(_x) for _x in ["To approve:  aido resume", thread_id, "approve"]),
            )
            log.info(
                "cli",
                msg=" ".join(
                    str(_x)
                    for _x in ["To revise:   aido resume", thread_id, '"revise <your feedback>"']
                ),
            )
            log.info(
                "cli",
                msg=" ".join(str(_x) for _x in ["To reject:   aido resume", thread_id, "reject"]),
            )

        elif interrupted_node == "verify_approval":
            log.info("cli", msg="=" * 80)
            log.info("cli", msg="FIX VERIFICATION REQUIRED")
            log.info("cli", msg="=" * 80)
            log.info("cli", msg="")
            log.info("cli", msg=f"Jira: {values.get('jira_key', '')}")
            log.info("cli", msg=f"Branch: {values.get('branch', '')}")
            log.info("cli", msg="")

            # Print formatted UAT summary (unit test table + test cases + re-test table)
            uat_summary = values.get("uat_summary", "")
            if uat_summary:
                log.info("cli", msg=uat_summary)
                log.info("cli", msg="")
            else:
                log.info("cli", msg="### Check Results")
                log.info("cli", msg=values.get("check_results", "(no check results)"))
                log.info("cli", msg="")
                log.info("cli", msg="### Files Changed")
                files = values.get("fix_implementation", "")[:2000]
                log.info("cli", msg=files)
                log.info("cli", msg="")

            log.info("cli", msg="-" * 80)
            log.info("cli", msg=f"Thread ID: {thread_id}")
            log.info("cli", msg="")
            log.info(
                "cli",
                msg=" ".join(
                    str(_x) for _x in ["To approve:  aido resume", thread_id, "approve --type fix"]
                ),
            )
            log.info(
                "cli",
                msg=" ".join(
                    str(_x)
                    for _x in [
                        "To fix:      aido resume",
                        thread_id,
                        '"fix <what needs fixing>" --type fix',
                    ]
                ),
            )
            log.info(
                "cli",
                msg=" ".join(
                    str(_x) for _x in ["To reject:   aido resume", thread_id, "reject --type fix"]
                ),
            )

        else:
            log.info("cli", msg=f"Graph paused at: {interrupted_node}")
            log.info("cli", msg=f"Resume with: aido resume {thread_id} <decision>")
    else:
        log.info("cli", msg="\n" + "=" * 80)
        log.info("cli", msg="FIX COMPLETE")
        log.info("cli", msg="=" * 80)
        log.info("cli", msg=result.get("report", "(no report)"))


def cmd_implement(args: argparse.Namespace) -> None:
    """Run the implement graph with human gates.

    The graph will pause at plan_approval and uat_approval nodes,
    waiting for human input via `aido resume`.
    """
    _preflight_quota_check()
    from aido.graphs import build_implement_graph

    depth = getattr(args, "depth", None)
    claude_model = _resolve_claude_model(depth)
    graph_config = _load_graph_config(args)
    graph = build_implement_graph()
    thread_id = str(uuid.uuid4())[:8]
    config = {"configurable": {"thread_id": thread_id}}
    register_run(thread_id, "implement", getattr(args, "spec", ""))

    no_branch = getattr(args, "no_branch", False)
    skip_research = getattr(args, "skip_research", False)
    log.info("cli", msg=f"Starting implementation workflow (thread: {thread_id})")
    log.info("cli", msg=f"Jira: {args.jira}")
    log.info("cli", msg=f"Spec: {args.spec}")
    if depth:
        log.info("cli", msg=f"Depth: {depth} (Claude model: {claude_model})")
    if no_branch:
        log.info("cli", msg="Mode: no-branch (commit directly to mvp)")
    if skip_research:
        log.info("cli", msg="Research: skipped")
    log.info("cli", msg="")

    result = _stream_graph(
        graph,
        {
            "spec": args.spec,
            "jira_key": args.jira,
            "claude_model": claude_model,
            "graph_config": graph_config,
            "no_branch": no_branch,
            "skip_research": skip_research,
            "messages": [],
        },
        config,
        "implement",
        query=args.spec,
    )

    # Check if interrupted (plan approval gate)
    _handle_interrupt(graph, result, config)


def cmd_resume(args: argparse.Namespace) -> None:
    """Resume an interrupted workflow with a human decision."""
    from langgraph.types import Command

    # Ensure API key is available for research graph fallbacks
    _load_api_key_from_keychain()

    graph_type = getattr(args, "type", "implement")
    replay_node = getattr(args, "replay", None)
    skip_node = getattr(args, "skip", None)
    restore_node = getattr(args, "restore", None)

    if graph_type == "go":
        _refuse_go_recovery_flags(replay_node, skip_node, restore_node)

    # Pre-flight: verify CLIs and API key before resuming to prevent checkpoint corruption
    if graph_type == "research":
        import shutil

        # claude and git are always required — without them no node can run or commit.
        # gemini is only needed for dual-mode runs; solo/API configs never call it so we
        # demote it to a warning to avoid blocking API-backed resume sessions.
        hard_required = [c for c in ("claude", "git") if not shutil.which(c)]
        if hard_required:
            log.info("cli", msg=f"Error: CLI(s) not found in PATH: {', '.join(hard_required)}")
            log.info(
                "cli",
                msg="Resuming without CLIs would corrupt the checkpoint with empty results.",
            )
            log.info("cli", msg=f"Ensure {', '.join(hard_required)} are in PATH before resuming.")
            return
        if not shutil.which("gemini"):
            log.info(
                "cli",
                msg="Warning: gemini not found in PATH — dual-mode nodes will fail if reached.",
            )
        from aido.auth import AuthError, check_family_available
        from aido.families import Family

        try:
            check_family_available(Family.GEMINI)
        except AuthError:
            log.info(
                "cli",
                msg="Warning: no authorized Gemini route is available — Gemini fallback will fail.",
            )
            log.info(
                "cli",
                msg="Keychain load may have failed. Check the authorized Gemini configuration.",
            )

    if graph_type == "go":
        from aido.go_graph import build_go_graph

        graph = build_go_graph(use_stubs=getattr(args, "stubs", False))
        handle = None
    elif graph_type == "fix":
        from aido.graphs import build_fix_graph

        graph = build_fix_graph()
        handle = _handle_fix_interrupt
    elif graph_type == "research":
        # All research types now use v2 graph
        from aido.graphs_research import build_research_graph

        graph = build_research_graph()
        handle = None
    elif graph_type == "review":
        from aido.graphs import build_review_graph

        graph = build_review_graph()
        handle = None
    else:
        from aido.graphs import build_implement_graph

        graph = build_implement_graph()
        handle = _handle_interrupt

    config = {"configurable": {"thread_id": args.thread_id}}

    # Handle --restore: rewind checkpoint to a saved snapshot
    if restore_node:
        _resume_restore(graph, config, graph_type, args.thread_id, restore_node)
        return

    # Handle --replay: re-run a specific node with saved input state
    if replay_node:
        _resume_replay(graph, config, graph_type, args.thread_id, replay_node)
        return

    # Handle --skip: load saved output for a node and continue past it
    if skip_node:
        _resume_skip(graph, config, graph_type, args.thread_id, skip_node)
        return

    log.info("cli", msg=f"Resuming {graph_type} thread {args.thread_id} with: {args.decision}")
    log.info("cli", msg="")

    # Clear pause signal on resume
    clear_pause(args.thread_id)

    if graph_type == "go":
        _resume_go(
            graph, config, args.thread_id, args.decision, stubs=getattr(args, "stubs", False)
        )
    elif handle is None:
        # Research/review: use streaming resume
        result = _stream_graph(graph, Command(resume=args.decision), config, graph_type)

        # Auto-commit recovery: if the graph returned nothing (terminal state)
        # but the checkpoint has an uncommitted report, commit it now.
        # This handles the case where the process crashed between synthesis
        # completing and the commit node running.
        key = "merged_report"
        if not result.get(key) and graph_type == "research":
            cp_state = graph.get_state(config)
            vals = cp_state.values or {}
            report_content = vals.get("report_content") or vals.get("merged_report")
            report_path = vals.get("report_path", "")
            already_committed = (
                report_path and os.path.exists(report_path) and os.path.getsize(report_path) > 0
            )
            if report_content and report_path and not already_committed:
                from aido.cli_backends import log_event

                msg = (
                    "[auto-commit] Report exists in state but was never committed — committing now"
                )
                log.info("cli", msg=f"  {msg}")
                log_event(msg)
                from aido.nodes import commit_report_node

                commit_report_node(vals)
                result["merged_report"] = vals.get("merged_report", "")

        log.info("cli", msg="\n" + "=" * 80)
        label = "UNIFIED CODE REVIEW" if graph_type == "review" else "RESEARCH SYNTHESIS"
        log.info("cli", msg=label)
        log.info("cli", msg="=" * 80)
        log.info("cli", msg=result.get(key, "(no output)"))
    else:
        result = graph.invoke(
            Command(resume=args.decision),
            config=config,
        )
        handle(graph, result, config)


def _refuse_go_recovery_flags(replay: str | None, skip: str | None, restore: str | None) -> None:
    """Exit 2 if ``--replay``, ``--skip`` or ``--restore`` was given for a go thread.

    Those paths stream the graph without saving the build manifest and print the
    research/review result, so a go run recovered through them loses its phase
    outputs and status. ``aido go --from <phase>`` re-runs a phase from the manifest.
    """
    for flag, value in (("--replay", replay), ("--skip", skip), ("--restore", restore)):
        if value:
            log.error(
                "go_resume_unsupported_flag",
                msg=(
                    f"  {flag} is not supported with --type go: it would not save the build "
                    "manifest. Re-run a phase with: aido go <spec> --task-id <id> --from <phase>"
                ),
            )
            raise SystemExit(2)


def _resume_go(graph, config: dict, thread_id: str, decision: str, *, stubs: bool) -> None:
    """Stream a go thread from its interrupt and save the manifest as ``aido go`` does."""
    from langgraph.types import Command

    values = graph.get_state(config).values or {}
    if not values.get("task_id"):
        log.error("go_resume_no_checkpoint", msg=f"  No go checkpoint for thread {thread_id}")
        raise SystemExit(1)
    spec = values.get("task_spec", "")
    result = _stream_graph(
        graph,
        Command(resume=decision),
        config,
        "go",
        query=spec,
        resume_flags="--stubs" if stubs else "",
    )
    _finish_go_run(
        result,
        graph,
        config,
        values["task_id"],
        spec=spec,
        go_config=values.get("go_config") or {},
        stubs=stubs,
    )


def _checkpoint_recovery_point(graph, config, node_name, *, checkpoint_prefix=None):
    """Return a checkpoint-native recovery point, if durable history is available."""
    from aido.checkpoint_recovery import find_recovery_point

    return find_recovery_point(
        graph,
        config,
        node_name,
        checkpoint_prefix=checkpoint_prefix,
    )


def _checkpoint_recovery_listing(graph, config):
    """Return checkpoint-native recovery points for ``aido snapshots`` inspection."""
    from aido.checkpoint_recovery import list_recovery_points

    return list_recovery_points(graph, config)


def _print_resume_result(result, graph_type):
    """Print the final output after a resume operation."""
    log.info("cli", msg="\n" + "=" * 80)
    label = "UNIFIED CODE REVIEW" if graph_type == "review" else "RESEARCH SYNTHESIS"
    key = "merged_report" if graph_type == "review" else "synthesis"
    log.info("cli", msg=label)
    log.info("cli", msg="=" * 80)
    log.info("cli", msg=result.get(key, "(no output)"))


def _resume_replay(graph, config, graph_type, thread_id, node_name):
    """Re-run a specific node from its durable checkpoint input state."""

    node_name = _resolve_node_alias(node_name)
    point = _checkpoint_recovery_point(graph, config, node_name)
    if point is not None:
        log.info(
            "cli",
            msg=(f"Replaying node '{node_name}' from checkpoint {point.checkpoint_id[:12]}"),
        )
        log.info("cli", msg="")
        clear_pause(thread_id)
        # The parent checkpoint is the durable input immediately before this node.
        # Streaming from it re-executes that node and creates a new history branch.
        result = _stream_graph(graph, None, point.parent_config, graph_type)
        _print_resume_result(result, graph_type)
        return

    log.info("cli", msg=f"Error: No durable checkpoint found for node '{node_name}'")
    _log_available_checkpoint_ids(graph, config)


def _log_available_checkpoint_ids(graph, config) -> None:
    """List durable checkpoint IDs on a replay/restore miss (plan AC: parity failure path)."""
    from aido.checkpoint_recovery import list_recovery_points

    points = list_recovery_points(graph, config)
    if not points:
        log.info("cli", msg="No durable checkpoints available for this thread.")
        return
    log.info("cli", msg="Available durable checkpoints:")
    for point in points:
        log.info("cli", msg=f"  {point.checkpoint_id[:12]}  {point.node_name}")


def _resolve_node_alias(node_name):
    """Resolve display labels and common aliases to actual LangGraph node names.

    The status display and progress events use short labels (e.g. ``gemini_research``)
    but LangGraph nodes have different names (e.g. ``gemini_researcher``). This map
    lets users pass either form to --skip, --replay, and --restore.
    """
    _NODE_ALIASES = {
        # Display label → actual LangGraph node name
        "gemini_research": "gemini_researcher",
        "claude_research": "claude_researcher",
        "synthesis": "merge_findings",
        "prompt_crafting": "craft_claude_search_prompt",
    }
    resolved = _NODE_ALIASES.get(node_name, node_name)
    if resolved != node_name:
        log.info("cli", msg=f"  (resolved alias '{node_name}' → '{resolved}')")
    return resolved


def _resume_skip(graph, config, graph_type, thread_id, node_name):
    """Skip a node by advancing the checkpoint past it, then continuing.

    Uses ``graph.update_state(config, values, as_node=node_name)`` to write
    the skip state into the checkpoint *as if* the named node had produced it.
    LangGraph then continues from the next node in the graph — the skipped
    node is never re-executed.

    Previous approach used ``Command(resume=skip_state)`` which re-executes
    the interrupted node (LangGraph's interrupt/resume semantics always
    re-run the node function).
    """
    node_name = _resolve_node_alias(node_name)
    point = _checkpoint_recovery_point(graph, config, node_name)
    if point is not None:
        log.info(
            "cli",
            msg=(
                f"Skipping node '{node_name}' — injecting checkpoint "
                f"{point.checkpoint_id[:12]} output"
            ),
        )
        log.info("cli", msg="")
        clear_pause(thread_id)
        # Recreate the completed-node checkpoint from the durable predecessor, then
        # continue from the newest branch head so the named node is not re-executed.
        graph.update_state(point.parent_config, values=point.state, as_node=node_name)
        result = _stream_graph(graph, None, config, graph_type)
        _print_resume_result(result, graph_type)
        return

    log.info(
        "cli", msg=f"No durable checkpoint found for '{node_name}' — skipping with empty output"
    )
    skip_state = {}

    log.info("cli", msg="")

    clear_pause(thread_id)

    # Advance the checkpoint as if node_name produced skip_state
    graph.update_state(config, values=skip_state, as_node=node_name)

    # Continue from the next node (None = resume from checkpoint)
    result = _stream_graph(graph, None, config, graph_type)
    _print_resume_result(result, graph_type)


def _resume_restore(graph, config, graph_type, thread_id, restore_arg):
    """Restore the checkpoint to a durable recovery point, rewinding the graph.

    ``restore_arg`` can be:
    - A node name (e.g. ``synthesis``).
    - A checkpoint ID prefix.

    This fixes corrupted checkpoints by overwriting the LangGraph checkpoint
    with a known-good snapshot. After restore, use ``aido resume`` to continue.
    """
    # Resolve display aliases for the node-name fallback path
    resolved_arg = _resolve_node_alias(restore_arg)

    point = _checkpoint_recovery_point(
        graph,
        config,
        resolved_arg,
        checkpoint_prefix=restore_arg,
    )
    if point is not None:
        rc = point.state.get("report_content", "")
        loop = point.state.get("current_loop", "?")
        log.info(
            "cli",
            msg=(
                f"Restoring checkpoint to '{point.node_name}' from durable checkpoint "
                f"{point.checkpoint_id}"
            ),
        )
        log.info("cli", msg=f"  Report: {len(rc)} chars, loop: {loop}")
        # ``update_state`` from the healthy parent creates a new branch head.  It
        # therefore repairs a corrupt latest row without mutating historical evidence.
        graph.update_state(point.parent_config, values=point.state, as_node=point.node_name)
        log.info(
            "cli",
            msg=(
                "Checkpoint restored. The graph will continue from the node after "
                f"'{point.node_name}'."
            ),
        )
        log.info("cli", msg=f"Run: aido resume {thread_id} continue --type {graph_type}")
        return

    log.info("cli", msg=f"Error: No durable checkpoint found for '{restore_arg}'")
    _log_available_checkpoint_ids(graph, config)


def cmd_pause(args: argparse.Namespace) -> None:
    """Request a pause for a running thread."""
    import signal

    if args.force:
        # Hard abort — find and kill the process
        import subprocess as sp

        try:
            out = sp.check_output(
                ["pgrep", "-f", f"aido.*{args.thread_id}"],
                text=True,
            ).strip()
            pids = [int(p) for p in out.split("\n") if p.strip()]
            for pid in pids:
                if pid != os.getpid():
                    os.kill(pid, signal.SIGTERM)
                    log.info("cli", msg=f"Sent SIGTERM to PID {pid}")
        except (sp.CalledProcessError, ValueError):
            log.info("cli", msg=f"No running process found for thread {args.thread_id}")
            log.info(
                "cli",
                msg="The SQLite checkpointer preserves state at the last completed node.",
            )
    else:
        # Graceful pause — write signal file
        request_pause(args.thread_id)


def cmd_snapshots(args: argparse.Namespace) -> None:
    """List snapshots for a thread."""
    import json

    # Checkpoint history is the recovery source of truth; node I/O remains local
    # debug data in its dedicated directory.
    config = {"configurable": {"thread_id": args.thread_id}}
    graph_type = getattr(args, "type", "research")
    if graph_type == "go":
        from aido.go_graph import build_go_graph

        graph = build_go_graph()
    elif graph_type == "fix":
        from aido.graphs import build_fix_graph

        graph = build_fix_graph()
    elif graph_type == "review":
        from aido.graphs import build_review_graph

        graph = build_review_graph()
    elif graph_type == "implement":
        from aido.graphs import build_implement_graph

        graph = build_implement_graph()
    else:
        from aido.graphs_research import build_research_graph

        graph = build_research_graph()
    checkpoint_points = _checkpoint_recovery_listing(graph, config)
    node_io_dir = get_node_io_dir(args.thread_id)
    if not os.path.isdir(node_io_dir) and not checkpoint_points:
        log.info("cli", msg=f"No snapshots found for thread {args.thread_id}")
        return

    files = sorted(os.listdir(node_io_dir)) if os.path.isdir(node_io_dir) else []
    node_io = [f for f in files if f.endswith(".json")]

    rm = RunMetadata.load_or_create(args.thread_id)
    if rm.sessions or rm.pause_count:
        log.info("cli", msg=rm.summary())
        log.info("cli", msg="")

    if node_io:
        log.info("cli", msg=f"Node I/O snapshots ({len(node_io)}):")
        for f in node_io:
            fpath = os.path.join(node_io_dir, f)
            try:
                with open(fpath) as fh:
                    data = json.load(fh)
                model = data.get("model", "")
                p_chars = data.get("prompt_chars", 0)
                r_chars = data.get("response_chars", 0)
                log.info("cli", msg=f"  {f}  [{model}] {p_chars}→{r_chars} chars")
            except (json.JSONDecodeError, OSError):
                log.info("cli", msg=f"  {f}")

    if checkpoint_points:
        log.info("cli", msg=f"\nCheckpoint recovery points ({len(checkpoint_points)}):")
        for point in checkpoint_points:
            log.info("cli", msg=f"  {point.checkpoint_id}  {point.node_name}")

    if not node_io and not checkpoint_points:
        log.info("cli", msg="No snapshots found.")

    log.info("cli", msg=f"\nNode I/O dir: {node_io_dir}")


def _handle_interrupt(graph, result, config):
    """Check graph state and print appropriate output for interrupts or completion."""
    state = graph.get_state(config)

    if state.next:
        # Graph is paused at an interrupt
        interrupted_node = state.next[0] if state.next else "unknown"
        values = state.values

        # Extract reviewer notes from Jira description if available
        jira_description = values.get("jira_description", "")
        reviewer_notes = _extract_jira_section(jira_description, "Notes for Reviewer")

        if interrupted_node == "plan_approval":
            log.info("cli", msg="=" * 80)
            log.info("cli", msg="PLAN REVIEW REQUIRED")
            log.info("cli", msg="=" * 80)
            log.info("cli", msg="")
            log.info("cli", msg=values.get("plan", "(no plan)"))
            log.info("cli", msg="")
            if reviewer_notes:
                log.info("cli", msg="-" * 80)
                log.info("cli", msg="NOTES FOR REVIEWER (from Jira spec):")
                log.info("cli", msg=reviewer_notes)
                log.info("cli", msg="")
            log.info("cli", msg="-" * 80)
            log.info("cli", msg=f"Thread ID: {config['configurable']['thread_id']}")
            log.info("cli", msg="")
            log.info(
                "cli",
                msg=" ".join(
                    str(_x)
                    for _x in [
                        "To approve:  aido resume",
                        config["configurable"]["thread_id"],
                        "approve",
                    ]
                ),
            )
            log.info(
                "cli",
                msg=" ".join(
                    str(_x)
                    for _x in [
                        "To revise:   aido resume",
                        config["configurable"]["thread_id"],
                        '"revise <your feedback>"',
                    ]
                ),
            )
            log.info(
                "cli",
                msg=" ".join(
                    str(_x)
                    for _x in [
                        "To reject:   aido resume",
                        config["configurable"]["thread_id"],
                        "reject",
                    ]
                ),
            )

        elif interrupted_node == "uat_approval":
            log.info("cli", msg="=" * 80)
            log.info("cli", msg="UAT REVIEW REQUIRED")
            log.info("cli", msg="=" * 80)
            log.info("cli", msg="")
            log.info("cli", msg=f"Jira: {values.get('jira_key', '')}")
            log.info("cli", msg=f"Branch: {values.get('branch', '')}")
            log.info("cli", msg="")

            # Print formatted UAT summary (unit test table + test cases)
            uat_summary = values.get("uat_summary", "")
            if uat_summary:
                log.info("cli", msg=uat_summary)
                log.info("cli", msg="")
            else:
                log.info("cli", msg="### Check Results")
                log.info("cli", msg=values.get("check_results", "(no check results)"))
                log.info("cli", msg="")
                log.info("cli", msg="### Files Changed")
                files = values.get("implementation", "")[:2000]
                log.info("cli", msg=files)
                log.info("cli", msg="")

            if reviewer_notes:
                log.info("cli", msg="-" * 80)
                log.info("cli", msg="NOTES FOR REVIEWER (from Jira spec):")
                log.info("cli", msg=reviewer_notes)
                log.info("cli", msg="")
            log.info("cli", msg="-" * 80)
            log.info("cli", msg=f"Thread ID: {config['configurable']['thread_id']}")
            log.info("cli", msg="")
            log.info(
                "cli",
                msg=" ".join(
                    str(_x)
                    for _x in [
                        "To approve:  aido resume",
                        config["configurable"]["thread_id"],
                        "approve",
                    ]
                ),
            )
            log.info(
                "cli",
                msg=" ".join(
                    str(_x)
                    for _x in [
                        "To fix:      aido resume",
                        config["configurable"]["thread_id"],
                        '"fix <what needs fixing>"',
                    ]
                ),
            )
            log.info(
                "cli",
                msg=" ".join(
                    str(_x)
                    for _x in [
                        "To reject:   aido resume",
                        config["configurable"]["thread_id"],
                        "reject",
                    ]
                ),
            )

        else:
            log.info("cli", msg=f"Graph paused at: {interrupted_node}")
            log.info(
                "cli",
                msg=f"Resume with: aido resume {config['configurable']['thread_id']} <decision>",
            )
    else:
        # Graph completed
        log.info("cli", msg="\n" + "=" * 80)
        log.info("cli", msg="IMPLEMENTATION COMPLETE")
        log.info("cli", msg="=" * 80)
        log.info("cli", msg=result.get("report", "(no report)"))


def cmd_status(args: argparse.Namespace) -> None:
    """Show progress of running aido graph executions."""
    import json as _json

    from aido.store_backend import StoreUnavailable

    statuses = read_all_status()
    if isinstance(statuses, StoreUnavailable):
        log.error(
            "cli",
            msg="Unable to read active aido runs: the run-status store is unreachable.",
        )
        return
    if not statuses:
        # Check the run registry for recently started runs that haven't reached
        # _stream_graph yet (TASK-0 T-03: aido.run_status rows, was runs.json).
        from aido.run_status_store import list_runs

        found_any = False
        runs = list_runs()
        if isinstance(runs, StoreUnavailable):
            log.error(
                "cli",
                msg="Unable to read active aido runs: the run-status store is unreachable.",
            )
            return
        for run in runs:
            pid = run.get("pid")
            if pid and _is_pid_alive(pid):
                elapsed = time.time() - run.get("started_at", time.time())
                mins, secs = divmod(int(elapsed), 60)
                query = run.get("query", "")
                display_query = f'"{query[:70]}..."' if len(query) > 70 else f'"{query}"'
                log.info("cli", msg=f"aido {run.get('graph_type', '?')} — {display_query}")
                log.info(
                    "cli",
                    msg=f"  Thread: {run.get('thread_id', '?')} | Elapsed: {mins}m {secs}s | Phase: initializing...",
                )
                log.info("cli", msg=f"  Started: {run.get('started_at_human', '?')}")
                log.info("cli", msg="")
                found_any = True
        if not found_any:
            log.info("cli", msg="No active aido runs.")
        return

    for i, s in enumerate(statuses):
        if i > 0:
            log.info("cli", msg="")
            log.info("cli", msg="-" * 80)
            log.info("cli", msg="")

        elapsed = time.time() - s.get("started_at", time.time())
        mins, secs = divmod(int(elapsed), 60)
        query = s.get("query", "")
        display_query = f'"{query[:70]}..."' if len(query) > 70 else f'"{query}"'

        log.info("cli", msg=f"aido {s.get('graph_type', '?')} — {display_query}")
        log.info(
            "cli",
            msg=f"  Thread: {s.get('thread_id', '?')} | Elapsed: {mins}m {secs}s | Loop: {s.get('loop', '?')}/{s.get('max_loops', '?')}",
        )
        log.info("cli", msg="")

        # Plan with status
        plan = s.get("plan", [])
        completed = {
            _NODE_TO_DISPLAY.get(n["name"], n["name"]) for n in s.get("completed_nodes", [])
        }
        active = s.get("active_nodes", {})
        completed_list = [
            {**n, "name": _NODE_TO_DISPLAY.get(n["name"], n["name"])}
            for n in s.get("completed_nodes", [])
        ]

        if plan:
            log.info("cli", msg="  Plan:")
            for step in plan:
                step_nodes = [n.strip() for n in step.split("+")]
                any_active = any(n in active for n in step_nodes)
                all_done = all(n in completed for n in step_nodes)

                if all_done:
                    dur = sum(n["duration_s"] for n in completed_list if n["name"] in step_nodes)
                    log.info("cli", msg=f"    ✓ {step} ({dur:.0f}s)")
                elif any_active:
                    parts = []
                    for n in step_nodes:
                        if n in active:
                            a = active[n]
                            info = a.get("phase", "")
                            if "iteration" in a:
                                info += f" {a['iteration']}"
                                if "max_iterations" in a:
                                    info += f"/{a['max_iterations']}"
                            if a.get("detail"):
                                info += f" ({a['detail'][:50]})"
                            node_elapsed = time.time() - a.get("started_at", time.time())
                            parts.append(f"{n}: {info} [{int(node_elapsed)}s]")
                        elif n in completed:
                            parts.append(f"{n}: done")
                    log.info("cli", msg=f"    ◉ {' | '.join(parts)}")
                else:
                    log.info("cli", msg=f"    ○ {step}")
            log.info("cli", msg="")

        # Usage
        usage = s.get("usage", {})
        if usage:
            log.info("cli", msg="  Usage:")
            for backend_key in ("claude-code", "gemini-cli"):
                bt = usage.get(backend_key)
                if not bt:
                    continue
                label = "Claude" if "claude" in backend_key else "Gemini"
                inp = bt.get("input_tokens", 0)
                out = bt.get("output_tokens", 0)
                calls = bt.get("calls", 0)
                dur = bt.get("duration_ms", 0) / 1000
                log.info(
                    "cli",
                    msg=f"    {label}: {inp:,} in / {out:,} out ({calls} calls, {dur:.1f}s)",
                )

    # Draft session display (active-draft-session.json)
    try:
        draft_path = _draft_session_file_path()
        if draft_path.exists():
            import json as _json

            draft_data = _json.loads(draft_path.read_text())
            d_status = draft_data.get("status", "?")
            if d_status in ("in_progress", "interrupted"):
                d_thread = draft_data.get("thread_id", "?")
                d_guided = draft_data.get("guided", False)
                d_smoke = draft_data.get("smoke", False)
                smoke_tag = " [smoke]" if d_smoke else ""
                graph_label = "aido draft research" if d_guided else "aido draft"
                log.info("cli", msg="")
                log.info(
                    "cli", msg=f"{graph_label}{smoke_tag} — thread: {d_thread} | status: {d_status}"
                )
    except Exception:  # noqa: BLE001, S110 — optional smoke-status display must not block the command
        pass


def cmd_usage(args: argparse.Namespace) -> None:
    """Show aggregated token usage from run logs."""
    from aido.cli_backends import (
        aggregate_usage,
        estimate_costs,
        estimate_run_cost,
        load_all_run_logs,
    )

    runs = load_all_run_logs(days=args.days)
    if not runs:
        period = f" (last {args.days} days)" if args.days else ""
        log.info("cli", msg=f"No run logs found{period}.")
        return

    agg = aggregate_usage(runs)
    costs = estimate_costs(agg)

    period = f"last {args.days} days" if args.days else "all time"
    log.info("cli", msg=f"\n=== aido usage — {len(runs)} run(s), {period} ===\n")

    total_in = 0
    total_out = 0
    total_calls = 0
    total_errors = 0
    total_elapsed = 0.0

    backend_labels = {
        "claude": "Claude (CLI)",
        "gemini": "Gemini (CLI)",
        "gemini-api": "Gemini (API)",
    }

    def _fmt_cost(usd: float) -> str:
        if usd < 0.01:
            return f"${usd:.4f}"
        return f"${usd:.2f}"

    for backend_key in ("claude", "gemini", "gemini-api"):
        bt = agg.get(backend_key)
        if not bt:
            continue
        label = backend_labels.get(backend_key, backend_key)
        inp = bt["input_tokens"]
        out = bt["output_tokens"]
        calls = bt["calls"]
        errors = bt["errors"]
        elapsed = bt["elapsed_s"]

        total_in += inp
        total_out += out
        total_calls += calls
        total_errors += errors
        total_elapsed += elapsed

        error_str = f", {errors} errors" if errors else ""
        backend_cost = costs["by_backend"].get(backend_key, 0.0)
        cost_str = f" ~{_fmt_cost(backend_cost)}" if backend_cost > 0 else ""
        if backend_key == "claude":
            cost_str = " (Max subscription)"
        log.info(
            "cli",
            msg=f"  {label}: {inp:,} in / {out:,} out ({calls} calls, {elapsed:.0f}s{error_str}){cost_str}",
        )

        if args.by_model and bt.get("models"):
            for model, mb in sorted(bt["models"].items()):
                m_err = f", {mb['errors']} err" if mb["errors"] else ""
                model_cost = costs["by_model"].get(model, {}).get("total", 0.0)
                m_cost_str = f" ~{_fmt_cost(model_cost)}" if model_cost > 0 else ""
                log.info(
                    "cli",
                    msg=f"    {model}: {mb['input_tokens']:,} in / {mb['output_tokens']:,} out "
                    f"({mb['calls']} calls, {mb['elapsed_s']:.0f}s{m_err}){m_cost_str}",
                )

    if total_in or total_out:
        error_str = f", {total_errors} errors" if total_errors else ""
        cost_total_str = f", est. {_fmt_cost(costs['total'])}" if costs["total"] > 0 else ""
        log.info(
            "cli",
            msg=f"\n  Total: {total_in:,} in / {total_out:,} out ({total_calls} calls, {total_elapsed:.0f}s{error_str}{cost_total_str})",
        )

    if args.runs:
        log.info("cli", msg="\n--- Per-Run Breakdown ---\n")
        for run in runs:
            run_in = sum(c.input_tokens for c in run.calls)
            run_out = sum(c.output_tokens for c in run.calls)
            run_calls = len(run.calls)
            run_errors = sum(1 for c in run.calls if not c.success)
            run_elapsed = sum(c.elapsed_s for c in run.calls)
            run_cost = estimate_run_cost(run)
            error_str = f", {run_errors} err" if run_errors else ""
            cost_str = f", ~{_fmt_cost(run_cost)}" if run_cost > 0 else ""
            log.info(
                "cli",
                msg=f"  {run.thread_id} ({run.started_at}): "
                f"{run_in:,} in / {run_out:,} out ({run_calls} calls, {run_elapsed:.0f}s{error_str}{cost_str})",
            )

    log.info("cli", msg="")


def cmd_models(_args: argparse.Namespace) -> None:
    """Show Claude model currency (TASK-0 T-06): env-pinned vs latest-seen per family."""
    from aido.tracking.model_currency import format_models_report

    log.info("cli", msg=format_models_report())


def cmd_quota(_args: argparse.Namespace) -> None:
    """Show remaining Gemini quota as reported by ``agy usage``."""
    from datetime import datetime

    from aido.quota_api import fetch_quota

    snapshot = fetch_quota(timeout_s=10)
    if snapshot.error:
        log.info("cli", msg=f"Error: {snapshot.error}")
        return
    if not snapshot.buckets:
        log.info("cli", msg="No quota data returned.")
        return

    now = datetime.now(UTC)
    log.info("cli", msg=f"{'Window':<30s} {'Remaining':>10s}   {'Resets in'}")
    log.info("cli", msg="-" * 65)
    for b in sorted(snapshot.buckets, key=lambda x: x.model_id):
        pct = f"{b.remaining_fraction * 100:.1f}%"
        if b.reset_time:
            try:
                reset_dt = datetime.fromisoformat(b.reset_time.replace("Z", "+00:00"))  # noqa: FURB162 — supports Python 3.10 parsing
                delta = reset_dt - now
                hours, remainder = divmod(int(delta.total_seconds()), 3600)
                mins = remainder // 60
                reset_display = f"{hours}h {mins}m" if hours > 0 else f"{mins}m"
            except ValueError:
                reset_display = b.reset_time
        else:
            reset_display = "?"
        log.info("cli", msg=f"  {b.model_id:<28s} {pct:>10s}   {reset_display}")


def _color(text: str, code: str) -> str:
    """ANSI color wrapper."""
    codes = {"green": "32", "yellow": "33", "red": "31", "dim": "2", "bold": "1"}
    return f"\033[{codes.get(code, '0')}m{text}\033[0m"


def _status_colored(status: str) -> str:
    """Color-code a status string."""
    if status in ("done", "completed"):
        return _color("done", "green")
    if status in ("running", "running...", "started"):
        return _color(status, "yellow")
    if status in ("failed", "error"):
        return _color(status, "red")
    if status in ("waiting", "paused"):
        return _color(status, "yellow")
    return status


def _format_ago(iso_ts: str) -> str:
    """Format an ISO timestamp as 'Xm ago'."""
    try:
        from datetime import datetime

        dt = datetime.fromisoformat(iso_ts.replace("Z", "+00:00"))  # noqa: FURB162 — supports Python 3.10 parsing
        delta = datetime.now(UTC) - dt
        total_s = int(delta.total_seconds())
        if total_s < 60:
            return f"{total_s}s ago"
        mins, secs = divmod(total_s, 60)
        if mins < 60:
            return f"{mins}m {secs}s ago"
        hours, mins = divmod(mins, 60)
        return f"{hours}h {mins}m ago"
    except (ValueError, TypeError):
        return ""


def cmd_progress(args: argparse.Namespace) -> None:
    """Show structured progress events for a run."""
    from aido.progress import get_active_run, read_progress

    run_id = getattr(args, "run_id", None)
    follow = getattr(args, "follow", False)

    if not run_id:
        run_id = get_active_run()
        if not run_id:
            log.info("cli", msg="No active run found. Specify a run ID: aido progress <run_id>")
            return

    events = read_progress(run_id)
    if not events:
        log.info("cli", msg=f"No progress events found for run {run_id}")
        return

    # Header
    first = events[0]
    graph_type = first.get("graph_type", "?")
    query = first.get("metadata", {}).get("query", "")
    display_query = f'"{query[:70]}..."' if len(query) > 70 else f'"{query}"' if query else ""
    status_event = next(
        (e for e in reversed(events) if e.get("event_type") == "run_completed"), None
    )
    run_status = status_event.get("status", "running") if status_event else "running"
    started_ts = first.get("timestamp", "")
    ago_str = _format_ago(started_ts) if started_ts else ""

    log.info("cli", msg=f"\n  Run: {run_id} ({graph_type})")
    if display_query:
        log.info("cli", msg=f"  Query: {display_query}")
    started_display = started_ts[:19].replace("T", " ") if started_ts else "?"
    log.info("cli", msg=f"  Started: {started_display}" + (f" ({ago_str})" if ago_str else ""))
    log.info("cli", msg=f"  Status: {_status_colored(run_status)}")
    log.info("cli", msg="")

    # Table
    log.info("cli", msg=f"  {'Node':<30s} {'Status':<12s} {'Duration':<12s} {'Tokens':<12s}")
    log.info("cli", msg=f"  {'-' * 30} {'-' * 12} {'-' * 12} {'-' * 12}")

    for e in events:
        etype = e.get("event_type", "")
        if etype == "node_completed":
            name = e.get("node_name", "?")
            dur = e.get("node_duration_s")
            dur_str = f"{dur:.1f}s" if dur is not None else "—"
            tok_in = e.get("input_tokens")
            tok_out = e.get("output_tokens")
            if tok_in or tok_out:
                tok_str = f"{tok_in or 0:,}→{tok_out or 0:,}"
            else:
                tok_str = "—"
            score = e.get("triage_score")
            score_str = f" (score: {score})" if score is not None else ""
            log.info(
                "cli",
                msg=f"  {name:<30s} {_status_colored('done'):<21s} {dur_str:<12s} {tok_str:<12s}{score_str}",
            )
        elif etype == "node_failed":
            name = e.get("node_name", "?")
            dur = e.get("node_duration_s")
            dur_str = f"{dur:.1f}s" if dur is not None else "—"
            err = e.get("error", "")[:40]
            log.info(
                "cli",
                msg=f"  {name:<30s} {_status_colored('failed'):<21s} {dur_str:<12s} {err}",
            )
        elif etype == "node_started":
            name = e.get("node_name", "?")
            if not any(
                ev.get("event_type") in ("node_completed", "node_failed")
                and ev.get("node_name") == name
                for ev in events
            ):
                log.info(
                    "cli",
                    msg=f"  {name:<30s} {_status_colored('running...'):<21s} {'...':<12s} {'...':<12s}",
                )
        elif etype == "gate_waiting":
            name = e.get("node_name", "?")
            log.info(
                "cli",
                msg=f"  {name:<30s} {_status_colored('waiting'):<21s} {'—':<12s} {'—':<12s}",
            )
        elif etype == "reflection_triggered":
            name = e.get("node_name", "?")
            level = e.get("reflection_level", "?")
            log.info(
                "cli",
                msg=f"  {'  └ ' + level + ' reflection':<30s} {_color('triggered', 'dim'):<21s} {'—':<12s} {'—':<12s}",
            )

    # Summary
    if status_event:
        total = status_event.get("elapsed_s", 0)
        node_count = status_event.get("metadata", {}).get("node_count", 0)
        mins, secs = divmod(int(total), 60)
        log.info("cli", msg=f"\n  Total: {mins}m {secs}s, {node_count} nodes")
    log.info("cli", msg="")

    # Follow mode
    if follow and not status_event:
        log.info("cli", msg="  Following... (Ctrl-C to stop)\n")
        seen = len(events)
        try:
            while True:
                time.sleep(1)
                current = read_progress(run_id)
                for e in current[seen:]:
                    etype = e.get("event_type", "")
                    name = e.get("node_name", "?")
                    if etype == "node_completed":
                        dur = e.get("node_duration_s")
                        dur_str = f"{dur:.1f}s" if dur is not None else "—"
                        tok_in = e.get("input_tokens")
                        tok_out = e.get("output_tokens")
                        tok_str = (
                            f"{tok_in or 0:,}→{tok_out or 0:,}" if (tok_in or tok_out) else "—"
                        )
                        log.info(
                            "cli",
                            msg=f"  {name:<30s} {_status_colored('done'):<21s} {dur_str:<12s} {tok_str:<12s}",
                        )
                    elif etype == "node_failed":
                        err = e.get("error", "")[:40]
                        log.info(
                            "cli",
                            msg=f"  {name:<30s} {_status_colored('failed'):<21s} {'—':<12s} {err}",
                        )
                    elif etype == "node_started":
                        log.info("cli", msg=f"  {name:<30s} {_status_colored('started'):<21s}")
                    elif etype == "run_completed":
                        total = e.get("elapsed_s", 0)
                        mins, secs = divmod(int(total), 60)
                        log.info(
                            "cli",
                            msg=f"\n  Run {_status_colored(e.get('status', '?'))}: {mins}m {secs}s",
                        )
                        return
                seen = len(current)
        except KeyboardInterrupt:
            log.info("cli", msg="\n  Stopped following.")


def cmd_telemetry(args: argparse.Namespace) -> None:
    """Summarize CLI call telemetry from ~/.aido/cli_telemetry.jsonl."""
    from aido.telemetry import summarize_telemetry

    summarize_telemetry(days=args.days)


def cmd_costs(args: argparse.Namespace) -> None:
    """Show ESTIMATED Gemini API costs from token-based ledger (not actual billing)."""
    import datetime
    import json

    from aido.cli_backends import _COST_ESTIMATE_LEDGER_PATH

    if not os.path.exists(_COST_ESTIMATE_LEDGER_PATH):
        log.info(
            "cli",
            msg="No cost estimates found. Estimates are recorded after API calls with token data.",
        )
        return

    thread_filter = getattr(args, "thread", None)
    days = getattr(args, "days", 30)
    cutoff = datetime.datetime.now() - datetime.timedelta(days=days)  # noqa: DTZ005 — historical local-time cutoff

    entries = []
    with open(_COST_ESTIMATE_LEDGER_PATH) as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                entry = json.loads(stripped)
                ts = datetime.datetime.fromisoformat(entry["ts"])
                if ts < cutoff:
                    continue
                if thread_filter and entry.get("thread_id") != thread_filter:
                    continue
                entries.append(entry)
            except (json.JSONDecodeError, KeyError):
                continue

    if not entries:
        log.info("cli", msg=f"No cost entries found (last {days} days).")
        return

    # Aggregate by model
    by_model: dict[str, dict] = {}
    total_cost = 0.0
    for e in entries:
        model = e.get("model", "unknown")
        cost = e.get("est_cost_usd", 0)
        total_cost += cost
        if model not in by_model:
            by_model[model] = {"calls": 0, "tokens_in": 0, "tokens_out": 0, "cost": 0.0}
        by_model[model]["calls"] += 1
        by_model[model]["tokens_in"] += e.get("tokens_in", 0)
        by_model[model]["tokens_out"] += e.get("tokens_out", 0)
        by_model[model]["cost"] += cost

    # Aggregate by thread
    by_thread: dict[str, float] = {}
    for e in entries:
        tid = e.get("thread_id", "?")
        by_thread[tid] = by_thread.get(tid, 0) + e.get("est_cost_usd", 0)

    log.info(
        "cli",
        msg=f"Gemini API Cost ESTIMATES (last {days} days) — token-based, not actual billing",
    )
    if thread_filter:
        log.info("cli", msg=f"  Thread: {thread_filter}")
    log.info("cli", msg=f"  Entries: {len(entries)}")
    log.info("cli", msg=f"  Estimated total: ${total_cost:.2f}")
    log.info("cli", msg="")

    log.info("cli", msg="By model:")
    for model, data in sorted(by_model.items(), key=lambda x: -x[1]["cost"]):
        log.info(
            "cli",
            msg=f"  {model}: ${data['cost']:.2f} ({data['calls']} calls, "
            f"{data['tokens_in']:,} in / {data['tokens_out']:,} out)",
        )
    log.info("cli", msg="")

    if not thread_filter and len(by_thread) > 1:
        log.info("cli", msg="By thread:")
        for tid, cost in sorted(by_thread.items(), key=lambda x: -x[1])[:10]:
            log.info("cli", msg=f"  {tid}: ${cost:.2f}")


def _decode_checkpoint_uuid_time(uuid_str: str):
    """Decode a UUID v6 checkpoint ID to a UTC datetime. Returns None on failure."""
    import datetime
    import uuid as uuidlib

    try:
        u = uuidlib.UUID(uuid_str)
        if u.version != 6:
            return None
        int_val = u.int
        # UUID v6 layout: top 48 bits = timestamp bits 12-59; version nibble; low 12 bits = timestamp bits 0-11
        time_high_mid = int_val >> 80
        time_low = (int_val >> 64) & 0xFFF
        ts_100ns = (time_high_mid << 12) | time_low
        # Convert from 100ns intervals since UUID epoch (1582-10-15) to Unix epoch
        _UUID6_EPOCH_OFFSET_S = 12219292800
        ts_s = ts_100ns / 1e7 - _UUID6_EPOCH_OFFSET_S
        return datetime.datetime.fromtimestamp(ts_s, tz=datetime.UTC)
    except Exception:  # noqa: BLE001 — malformed UUID timestamps have no timestamp
        return None


def _prune_checkpoint_db(
    db_path: str,
    *,
    keep_threads: "int | None",
    older_than_days: "int | None",
    dry_run: bool,
) -> None:
    """Core checkpoint pruning logic. Prunes by age, count, or both (union of criteria)."""
    import datetime
    import sqlite3

    conn = sqlite3.connect(db_path)
    try:
        rows = conn.execute(
            "SELECT thread_id, COUNT(*) as cnt, MAX(checkpoint_id) as last_id "
            "FROM checkpoints GROUP BY thread_id ORDER BY last_id DESC, cnt DESC"
        ).fetchall()

        if not rows:
            log.info("cli", msg="No checkpoints found.")
            return

        db_size_before = os.path.getsize(db_path)

        run_threads = [r for r in rows if len(r[0]) <= 16 and not r[0].startswith("test")]
        test_threads = [r for r in rows if r not in run_threads]

        total_checkpoints = sum(r[1] for r in rows)
        test_checkpoints = sum(r[1] for r in test_threads)
        run_checkpoints = sum(r[1] for r in run_threads)

        log.info("cli", msg=f"Checkpoint DB: {db_size_before / 1024 / 1024:.1f} MB")
        log.info(
            "cli",
            msg=f"  Total threads: {len(rows)} ({len(run_threads)} runs, {len(test_threads)} test)",
        )
        log.info(
            "cli",
            msg=f"  Total checkpoints: {total_checkpoints:,} ({run_checkpoints:,} run, {test_checkpoints:,} test)",
        )
        log.info("cli", msg="")

        # Always prune test threads
        threads_to_prune: set[str] = {r[0] for r in test_threads}

        # Age-based pruning: prune run threads whose last checkpoint is older than N days
        if older_than_days is not None:
            cutoff = datetime.datetime.now(tz=datetime.UTC) - datetime.timedelta(
                days=older_than_days
            )
            for thread_id, _cnt, last_id in run_threads:
                ts = _decode_checkpoint_uuid_time(last_id)
                if ts is not None and ts < cutoff:
                    threads_to_prune.add(thread_id)

        # Count-based pruning: keep N most recent, prune the rest
        if keep_threads is not None and len(run_threads) > keep_threads:
            for r in run_threads[keep_threads:]:
                threads_to_prune.add(r[0])

        threads_list = sorted(threads_to_prune)
        checkpoints_to_remove = sum(r[1] for r in rows if r[0] in threads_to_prune)

        if not threads_list:
            log.info("cli", msg="Nothing to prune.")
            return

        log.info(
            "cli",
            msg=f"Will prune: {len(threads_list)} threads, ~{checkpoints_to_remove:,} checkpoints",
        )
        if keep_threads is not None:
            log.info(
                "cli",
                msg=f"  Keeping: {min(len(run_threads), keep_threads)} most recent run threads (--keep {keep_threads})",
            )
        if older_than_days is not None:
            log.info("cli", msg=f"  Pruning threads older than {older_than_days} days")

        if dry_run:
            log.info("cli", msg="\n  (dry run — no changes made)")
            return

        placeholders = ",".join("?" * len(threads_list))
        conn.execute(
            f"DELETE FROM writes WHERE thread_id IN ({placeholders})",
            threads_list,
        )
        conn.execute(
            f"DELETE FROM checkpoints WHERE thread_id IN ({placeholders})",
            threads_list,
        )
        conn.commit()

        log.info("cli", msg="  Vacuuming...")
        conn.execute("VACUUM")

        db_size_after = os.path.getsize(db_path)
        saved = db_size_before - db_size_after
        log.info("cli", msg=f"\n  Before: {db_size_before / 1024 / 1024:.1f} MB")
        log.info("cli", msg=f"  After:  {db_size_after / 1024 / 1024:.1f} MB")
        log.info("cli", msg=f"  Saved:  {saved / 1024 / 1024:.1f} MB")
    finally:
        conn.close()


_AUTO_PRUNE_THRESHOLD_MB = 500


def _auto_prune_if_needed(threshold_mb: int = _AUTO_PRUNE_THRESHOLD_MB) -> None:
    """Auto-prune checkpoint DB at aido research startup when it exceeds the size threshold."""
    from aido.graphs import _legacy_checkpoint_db_path

    db_path = _legacy_checkpoint_db_path()
    if not os.path.exists(db_path):
        return
    db_size_mb = os.path.getsize(db_path) / 1024 / 1024
    if db_size_mb < threshold_mb:
        return

    log.info(
        "cli",
        msg=f"⚠️  Checkpoint DB is {db_size_mb:.0f} MB (>{threshold_mb} MB) — auto-pruning threads older than 30 days...",
    )
    _prune_checkpoint_db(db_path, keep_threads=None, older_than_days=30, dry_run=False)
    log.info("cli", msg="")


def cmd_prune(args: argparse.Namespace) -> None:
    """Prune historical SQLite checkpoints and orphaned Postgres run-status rows."""
    from aido.graphs import _legacy_checkpoint_db_path

    keep_threads: int | None = getattr(args, "keep", None)
    older_than_days: int | None = getattr(args, "older_than", None)
    dry_run = getattr(args, "dry_run", False)

    # Default: if neither criterion is specified, use --older-than 30
    if keep_threads is None and older_than_days is None:
        older_than_days = 30

    db_path = _legacy_checkpoint_db_path()

    if not os.path.exists(db_path):
        log.info("cli", msg="No checkpoint database found.")
    else:
        _prune_checkpoint_db(
            db_path,
            keep_threads=keep_threads,
            older_than_days=older_than_days,
            dry_run=dry_run,
        )

    # Step 2: prune orphaned status files (owning process dead)
    log.info("cli", msg="")
    _prune_orphaned_status_files(dry_run=dry_run)


def _prune_orphaned_status_files(*, dry_run: bool) -> None:
    """Mark orphaned aido.run_status rows failed (running rows whose PID is dead).

    TASK-0 T-03: run status lives in ``aido.run_status`` (was ~/.aido/status/*.json).
    A SIGKILL'd run leaves a ``status='running'`` row with a dead PID; pruning marks
    it ``failed`` (row kept for history) so it no longer shows in ``aido status``.
    """
    from aido.run_status_store import find_orphaned, mark_orphaned_failed

    orphaned = find_orphaned()
    if not orphaned:
        log.info("cli", msg="No orphaned status files")
        return

    if dry_run:
        log.info("cli", msg=f"Would prune {len(orphaned)} orphaned status files (dry run)")
        for tid in orphaned:
            log.info("cli", msg=f"  {tid}")
        return

    removed = mark_orphaned_failed(orphaned)
    log.info("cli", msg=f"Pruned {removed} orphaned status files")


def cmd_hot_config(args: argparse.Namespace) -> None:
    """Set or clear hot config overrides for a running thread."""
    import json

    from aido.cli_backends import (
        clear_hot_config,
        load_hot_config,
        write_hot_config,
    )

    thread_id = args.thread_id

    if args.clear:
        if clear_hot_config(thread_id):
            log.info("cli", msg=f"Cleared hot config for {thread_id}")
        else:
            log.info("cli", msg=f"No hot config found for {thread_id}")
        return

    if args.show:
        existing = load_hot_config(thread_id)
        if existing:
            log.info("cli", msg=json.dumps(existing, indent=2))
        else:
            log.info("cli", msg=f"No hot config for {thread_id}")
        return

    # Parse key=value pairs
    if not args.overrides:
        log.info("cli", msg="Usage: aido hot-config <thread_id> key=value [key=value ...]")
        log.info("cli", msg="       aido hot-config <thread_id> --show")
        log.info("cli", msg="       aido hot-config <thread_id> --clear")
        return

    overrides = {}
    for kv in args.overrides:
        if "=" not in kv:
            log.info("cli", msg=f"Invalid override (expected key=value): {kv}")
            return
        key, val = kv.split("=", 1)
        try:
            overrides[key] = int(val)
        except ValueError:
            try:
                overrides[key] = float(val)
            except ValueError:
                overrides[key] = val

    # Merge with existing overrides
    existing = load_hot_config(thread_id)
    existing.update(overrides)
    written_path = write_hot_config(thread_id, existing)
    log.info("cli", msg=f"Hot config written to {written_path}")
    log.info("cli", msg=f"  Overrides: {json.dumps(existing)}")
    log.info("cli", msg="  Will be applied before the next node in the running graph.")


def cmd_spend(args: argparse.Namespace) -> None:
    """Record or view ACTUAL Gemini API spend from billing dashboard."""
    from aido.spend_store import load_spend_reports, record_spend

    # "aido spend gemini" — argparse routes positional "gemini" here before subparser
    if args.amount == "gemini":
        cmd_spend_gemini(args)
        return

    budget = 100.0

    if args.amount is not None:
        # Record a new spend report
        try:
            amount = float(args.amount)
        except (ValueError, TypeError):
            log.error(
                "cli",
                msg=f"Invalid amount: {args.amount!r}. Use a number (e.g., 8.43) or 'gemini'.",
            )
            return
        record_spend(amount_usd=amount, budget_usd=budget, note=args.note or "")
        log.info(
            "cli",
            msg=f"Recorded: ${amount:.2f}/{budget:.0f} — ${budget - amount:.2f} remaining",
        )
        return

    # Show spend history
    entries = load_spend_reports()

    if not entries:
        log.info("cli", msg="No spend reports found.")
        return

    latest = entries[-1]
    log.info("cli", msg=f"Gemini API Spend Reports ({len(entries)} entries)")
    log.info(
        "cli",
        msg=f"  Latest: ${latest['amount_usd']:.2f}/{budget:.0f} "
        f"(${latest['remaining_usd']:.2f} remaining) — {latest['ts'][:10]}",
    )
    if latest.get("note"):
        log.info("cli", msg=f"  Note: {latest['note']}")
    log.info("cli", msg="")

    if len(entries) > 1:
        log.info("cli", msg="History:")
        for e in entries[-10:]:
            note = f" — {e['note']}" if e.get("note") else ""
            log.info("cli", msg=f"  {e['ts'][:10]}: ${e['amount_usd']:.2f}{note}")


def cmd_spend_gemini(args: argparse.Namespace) -> None:
    """Show Gemini API usage summary from platform integration DB for the current month."""
    import time

    try:
        import httpx
    except ImportError:
        log.error("cli", msg="httpx is required: pip install httpx")
        return

    base = (platform_env("API_URL") or "").rstrip("/")
    api_key = platform_env("API_KEY") or ""
    if not base or not api_key:
        log.error(
            "cli",
            msg=f"{platform_env_name('API_URL')} and {platform_env_name('API_KEY')} must be set",
        )
        return

    year_month = getattr(args, "year_month", None) or time.strftime("%Y-%m")
    url = f"{base}/api/v1/usage/gemini/spend"
    try:
        resp = httpx.get(
            url,
            params={"year_month": year_month},
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=10.0,
        )
        resp.raise_for_status()
    except Exception as exc:  # noqa: BLE001 — optional spend lookup must fail open
        log.error("cli", msg=f"Failed to fetch Gemini spend: {exc}")
        return

    data = resp.json()
    total = data.get("total_calls", 0)
    success = data.get("successful_calls", 0)
    dr = data.get("dr_calls", 0)
    tokens_in = data.get("total_input_tokens", 0)
    tokens_out = data.get("total_output_tokens", 0)
    by_tier = data.get("by_tier") or {}
    by_model = data.get("by_model") or {}

    log.info("cli", msg=f"Gemini usage — {year_month}")
    log.info("cli", msg=f"  Calls:  {success}/{total} successful, {dr} deep-research")
    log.info("cli", msg=f"  Tokens: {tokens_in:,} in / {tokens_out:,} out")
    if by_tier:
        tier_str = ", ".join(f"{t}: {c}" for t, c in sorted(by_tier.items()))
        log.info("cli", msg=f"  By tier: {tier_str}")
    if by_model:
        model_str = ", ".join(f"{m}: {c}" for m, c in sorted(by_model.items()))
        log.info("cli", msg=f"  By model: {model_str}")


def _resolve_task_id(args: argparse.Namespace) -> str:
    """Resolve task ID from CLI args: --jira > --task-id > auto-slug from spec."""
    if getattr(args, "jira", None):
        return args.jira
    if getattr(args, "task_id", None):
        return args.task_id
    # Auto-generate from spec: lowercase, replace non-alnum with hyphens, truncate
    slug = args.spec.lower().strip()
    slug = _re.sub(r"[^a-z0-9]+", "-", slug).strip("-")[:40]
    return slug or "meta-run"


def cmd_video(args: argparse.Namespace) -> None:
    """Analyse a video file via the two-tier CV → Gemini pipeline."""
    from aido.video.graph import run_video_analysis
    from aido.video.nodes.env_validate import VideoConfig

    config = VideoConfig(
        ocr=args.ocr,
        scene_detector=args.scene_detector,
        ui_detection=args.ui_detection,
        use_paid_tier=args.use_paid_tier,
        cv_only=args.cv_only,
        check_only=args.check_only,
        threshold=args.threshold,
        model=args.model,
        prompt=args.prompt,
        output=args.output,
    )

    log.info("cli", msg="\n  aido video — two-tier video analysis")
    log.info("cli", msg=f"  File: {args.filepath}")
    log.info("cli", msg=f"  CV-only: {args.cv_only}")
    log.info("cli", msg=f"  Scene detector: {args.scene_detector}")
    log.info("cli", msg=f"  OCR: {args.ocr}")
    log.info("cli", msg="")

    final_state = run_video_analysis(
        file_path=args.filepath,
        config=config,
        prompt=args.prompt,
    )
    result = final_state.get("result")
    if result:
        log.info("cli", msg=f"\n  Status: {result.status}")
        log.info("cli", msg=f"  Output: {result.output_path}")
        log.info("cli", msg=f"  Scenes: {len(result.scenes)}")
        if result.llm_fallback:
            import sys as _sys

            _sys.stderr.write("[WARNING] LLM quota exhausted — Tier 2 only (CV + OCR).\n")


def cmd_go(args: argparse.Namespace) -> None:
    """Run the full SDLC pipeline: research → plan → implement → verify → review → PR."""
    from aido.tracking.model_currency import emit_currency_info

    emit_currency_info()

    from aido.build_manifest import inject_manifest_into_state, load_manifest
    from aido.go_config import load_go_config
    from aido.go_graph import build_go_graph

    spec = args.spec
    task_id = _resolve_task_id(args)
    run_mode = args.mode
    complexity_override = getattr(args, "complexity", None)
    config_path = getattr(args, "config", None)

    thread_id = str(uuid.uuid4())[:8]
    config = {"configurable": {"thread_id": thread_id}}

    start_from = getattr(args, "start_from", None)
    stop_after = getattr(args, "stop_after", None)

    # Load unified go config
    go_cfg = load_go_config(config_path, run_mode=run_mode)

    # CLI overrides
    base_branch_override = getattr(args, "base_branch", None)
    if base_branch_override:
        go_cfg.base_branch = base_branch_override
    stack_override = getattr(args, "stack", None)
    if stack_override:
        go_cfg.stack_override = stack_override
    research_config_override = getattr(args, "research_config", None)
    if research_config_override:
        go_cfg.research_config_path = research_config_override

    # Load existing build manifest (if any)
    manifest = load_manifest(task_id)

    log.info("cli", msg="\n  aido go — SDLC pipeline")
    log.info("cli", msg=f"  Thread: {thread_id}")
    log.info("cli", msg=f"  Spec: {spec[:100]}")
    log.info("cli", msg=f"  Task ID: {task_id}")
    log.info("cli", msg=f"  Mode: {run_mode}")
    if config_path:
        log.info("cli", msg=f"  Config: {config_path}")
    if go_cfg.base_branch != "main":
        log.info("cli", msg=f"  Base branch: {go_cfg.base_branch}")
    if complexity_override:
        log.info("cli", msg=f"  Complexity: {complexity_override} (override)")
    if start_from:
        log.info("cli", msg=f"  Starting from: {start_from}")
    if stop_after:
        log.info("cli", msg=f"  Stopping after: {stop_after}")
    if manifest:
        log.info(
            "cli",
            msg=f"  Manifest: loaded ({manifest.status}, {len(manifest.runs)} prior runs)",
        )
    elif start_from:
        log.info("cli", msg=f"  Manifest: none — --from {start_from} will have empty prior state")

    # Build graph — use real flow nodes unless --stubs flag
    use_stubs = getattr(args, "stubs", False)
    graph = build_go_graph(use_stubs=use_stubs, go_config=go_cfg)
    if use_stubs:
        log.info("cli", msg="  (running with stub flow nodes)")
    log.info("cli", msg="")

    initial_state = {
        "task_spec": spec,
        "task_id": task_id,
        "task_description": "",
        "run_mode": run_mode,
        "retry_count": 0,
        "go_config": go_cfg.to_dict(),
    }

    # Thread current branch into state so downstream nodes don't need git rev-parse
    import subprocess as _sp

    try:
        _branch_result = _sp.run(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            cwd=os.environ.get("AIDO_PROJECT_ROOT") or None,
            check=False,
        )
        if _branch_result.returncode == 0 and _branch_result.stdout.strip():
            initial_state["branch"] = _branch_result.stdout.strip()
    except (OSError, _sp.TimeoutExpired):
        pass

    if complexity_override:
        initial_state["complexity"] = complexity_override
    if start_from:
        initial_state["start_from"] = start_from
    if stop_after:
        initial_state["stop_after"] = stop_after
    if getattr(args, "no_gemini", False):
        initial_state["skip_gemini"] = True

    # Inject prior phase outputs from manifest (for --from resume)
    if start_from and manifest:
        initial_state = inject_manifest_into_state(manifest, initial_state)

    # Register run
    register_run(thread_id, "go", spec)

    # Stream the graph
    result = _stream_graph(
        graph,
        initial_state,
        config,
        "go",
        query=spec,
        resume_flags="--stubs" if use_stubs else "",
    )

    _finish_go_run(
        result, graph, config, task_id, spec=spec, go_config=go_cfg.to_dict(), stubs=use_stubs
    )


def _finish_go_run(
    result: dict, graph, config: dict, task_id: str, *, spec: str, go_config: dict, stubs: bool
):
    """Save the build manifest for one go session, print its summary, exit 1 if it halted.

    Shared by ``aido go`` and ``aido resume --type go``. ``result`` holds the
    node outputs of this session only; ``update_manifest_from_state`` merges
    them into the task's manifest and records the run (with ``halt_reason``).
    A session that stopped before the end (at a gate, on ``aido pause`` or a
    timeout) is reported as paused at its next node, never as complete.
    """
    from aido.build_manifest import (
        _PHASE_OUTPUT_KEYS,
        BuildManifest,
        load_manifest,
        save_manifest,
        update_manifest_from_state,
    )

    thread_id = config["configurable"]["thread_id"]
    manifest = load_manifest(task_id)
    if manifest is None:
        manifest = BuildManifest(
            task_id=task_id,
            spec=spec,
            project_root=os.environ.get("AIDO_PROJECT_ROOT", ""),
            base_branch=go_config.get("base_branch", "main"),
            go_config=go_config,
        )
    phases_run = []
    for phase, key in _PHASE_OUTPUT_KEYS:
        val = result.get(key)
        if val and ((isinstance(val, dict) and len(val) > 0) or (isinstance(val, str) and val)):
            phases_run.append(phase)
    manifest = update_manifest_from_state(manifest, result, thread_id, phases_run)
    manifest_path = save_manifest(manifest)

    pr_url = result.get("pr_url", "")
    if pr_url:
        log.info("cli", msg=f"\n  PR: {pr_url}")
    log.info("cli", msg=f"\n  Manifest: {manifest_path} ({manifest.status})")
    halt_reason = result.get("halt_reason", "")
    if halt_reason:
        log.error(
            "go_run_failed",
            msg=f"  aido go FAILED: {halt_reason}, nothing committed (thread: {thread_id})",
            halt_reason=halt_reason,
        )
        raise SystemExit(1)
    stopped = graph.get_state(config)
    if stopped.next:
        log.info("cli", msg=f"  aido go paused at {stopped.next[0]} (thread: {thread_id})")
        if stopped.interrupts:
            flags = " --stubs" if stubs else ""
            log.info(
                "cli", msg=f"  Resume with: aido resume {thread_id} <decision> --type go{flags}"
            )
        return
    log.info("cli", msg=f"  aido go complete (thread: {thread_id})")


def cmd_queue(args: argparse.Namespace) -> None:
    """Manage the research run queue."""
    from aido.queue import add, clean, list_active, list_completed, list_pending, remove, start

    subcmd = args.queue_command

    if subcmd == "add":
        spec = add(
            args.prompt,
            depth=args.depth,
            config=args.config,
            output=args.output,
        )
        log.info("cli", msg=f"Added to queue: run {spec['id']:03d} — {spec['prompt'][:50]}")

    elif subcmd == "status":
        pending = list_pending()
        active = list_active()
        completed = list_completed()

        if not pending and not active and not completed:
            log.info("cli", msg="Queue is empty.")
            return

        if active:
            log.info("cli", msg=f"\n  Active ({len(active)}):")
            for r in active:
                log.info(
                    "cli",
                    msg=f"    [{r['id']:03d}] {r['prompt'][:60]}... (depth={r['depth']})",
                )

        if pending:
            log.info("cli", msg=f"\n  Pending ({len(pending)}):")
            for r in pending:
                log.info(
                    "cli",
                    msg=f"    [{r['id']:03d}] {r['prompt'][:60]}... (depth={r['depth']})",
                )

        if completed:
            log.info("cli", msg=f"\n  Completed ({len(completed)}):")
            for r in completed:
                status = r.get("status", "?")
                dur = r.get("duration_s", "?")
                log.info(
                    "cli",
                    msg=f"    [{r['id']:03d}] {status} ({dur}s) — {r['prompt'][:50]}...",
                )

        log.info("cli", msg="")

    elif subcmd == "start":
        start(parallel=args.parallel)

    elif subcmd == "remove":
        if remove(args.run_id):
            log.info("cli", msg=f"Removed run {args.run_id:03d}")
        else:
            log.info("cli", msg=f"Run {args.run_id:03d} not found in pending queue")

    elif subcmd == "clean":
        count = clean()
        log.info("cli", msg=f"Cleaned {count} completed runs")


def cmd_test_backends(args: argparse.Namespace) -> None:
    """Quick test of CLI backends."""
    from aido.cli_backends import GEMINI_MODEL_RESEARCH

    log.info("cli", msg="Testing Claude Code CLI...")
    claude_resp = call_turn(
        None,
        "Say 'hello from Claude' in one sentence.",
        family=Family.CLAUDE,
        model="sonnet",
        max_turns=1,
    )
    log.info("cli", msg=f"  Backend: {claude_resp.backend}")
    log.info("cli", msg=f"  Success: {claude_resp.success}")
    log.info(
        "cli",
        msg=f"  Content: {claude_resp.content[:200] if claude_resp.content else claude_resp.error}",
    )

    log.info("cli", msg="\nTesting Gemini CLI...")
    gemini_resp = call_turn(
        None,
        "Say 'hello from Gemini' in one sentence.",
        family=Family.GEMINI,
        model=GEMINI_MODEL_RESEARCH,
    )
    log.info("cli", msg=f"  Backend: {gemini_resp.backend}")
    log.info("cli", msg=f"  Success: {gemini_resp.success}")
    log.info(
        "cli",
        msg=f"  Content: {gemini_resp.content[:200] if gemini_resp.content else gemini_resp.error}",
    )

    log.info("cli", msg="\nTesting Gemini REST API...")
    _load_api_key_from_keychain()
    from aido.cli_backends import check_gemini_api

    api_ok, api_msg = check_gemini_api(validate=True)
    log.info("cli", msg=f"  Available: {api_ok}")
    if api_ok:
        from aido.cli_backends import invoke_interactions_api

        api_resp = invoke_interactions_api(
            "Say 'hello from Gemini API' in one sentence.", model="gemini-3-flash-low"
        )
        log.info("cli", msg=f"  Backend: {api_resp.backend}")
        log.info("cli", msg=f"  Success: {api_resp.success}")
        log.info(
            "cli",
            msg=f"  Content: {api_resp.content[:200] if api_resp.content else api_resp.error}",
        )
    else:
        log.info("cli", msg=f"  Reason: {api_msg}")


def cmd_reflect(args: argparse.Namespace) -> None:
    """View and manage reflection proposals."""
    from aido.reflection import (
        _format_audit_log,
        _format_experience_bank,
        _format_pending_proposals,
        _format_run_history,
        _format_run_review,
    )
    from aido.reflection_db import (
        approve_proposal,
        get_audit_log,
        get_pending_proposals,
        get_recent_runs,
        get_similar_experiences,
        reject_proposal,
        search_experiences,
    )

    subcmd = getattr(args, "reflect_cmd", None)
    if not subcmd:
        log.info(
            "cli",
            msg="Usage: aido reflect {log|pending|approve|reject|experience|history|review}",
        )
        return

    if subcmd == "log":
        level = getattr(args, "level", None)
        run_id = getattr(args, "run", None)
        limit = getattr(args, "last", 20)
        entries = get_audit_log(run_id=run_id, level=level, limit=limit)
        log.info("cli", msg=_format_audit_log(entries))

    elif subcmd == "pending":
        proposals = get_pending_proposals()
        log.info("cli", msg=_format_pending_proposals(proposals))

    elif subcmd == "approve":
        pid = args.id
        if approve_proposal(pid):
            log.info("cli", msg=f"Proposal {pid} approved.")
        else:
            log.info("cli", msg=f"Proposal {pid} not found or already processed.")

    elif subcmd == "reject":
        pid = args.id
        reason = getattr(args, "reason", "")
        if reject_proposal(pid, reason=reason):
            log.info(
                "cli",
                msg=f"Proposal {pid} rejected." + (f" Reason: {reason}" if reason else ""),
            )
        else:
            log.info("cli", msg=f"Proposal {pid} not found or already processed.")

    elif subcmd == "experience":
        graph_type = getattr(args, "graph_type", None)
        search_query = getattr(args, "search", None)
        limit = getattr(args, "last", 20)
        if search_query:
            entries = search_experiences(search_query, graph_type=graph_type, limit=limit)
        elif graph_type:
            entries = get_similar_experiences(graph_type, limit=limit)
        else:
            entries = get_similar_experiences("research", limit=limit)
        log.info("cli", msg=_format_experience_bank(entries))

    elif subcmd == "history":
        graph_type = getattr(args, "graph_type", None) or "research"
        limit = getattr(args, "last", 20)
        runs = get_recent_runs(graph_type, limit=limit)
        log.info("cli", msg=_format_run_history(runs))

    elif subcmd == "review":
        run_id = args.run_id
        entries = get_audit_log(run_id=run_id)
        log.info("cli", msg=_format_run_review(run_id, entries))


def _get_aido_repo() -> str:
    """Return the aido source repo root (parent of src/aido/)."""
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _check_deps_and_auto_update() -> None:
    """Auto-reinstall aido if pyproject.toml dependencies have changed.

    Hash-based staleness check: hashes the [project.dependencies] section of
    pyproject.toml and compares against a stored hash. If different, runs
    `pip install -e .` automatically. Happy path (hashes match): <10ms.

    Respects AIDO_NO_DEP_CHECK=1 for CI/automated environments.
    """
    if os.environ.get("AIDO_NO_DEP_CHECK") == "1":
        return

    import hashlib
    import subprocess as _sp
    import tomllib

    aido_repo = _get_aido_repo()
    pyproject_path = os.path.join(aido_repo, "pyproject.toml")
    hash_path = os.path.join(_aido_data_dir(), "deps_hash")

    try:
        with open(pyproject_path, "rb") as f:
            data = tomllib.load(f)

        # Hash only the core dependencies list (sorted for stability)
        deps = sorted(data.get("project", {}).get("dependencies", []))
        current_hash = hashlib.sha256("\n".join(deps).encode()).hexdigest()[:16]

        # Compare against stored hash
        stored_hash = ""
        if os.path.exists(hash_path):
            with open(hash_path) as f:
                stored_hash = f.read().strip()

        if current_hash == stored_hash:
            return  # Happy path — deps unchanged

        # Deps changed — auto-reinstall
        # Prefer uv (handles uv tool envs where pip is absent); fall back to pip.
        log.info("cli", msg="  [aido] Dependencies changed — updating...")
        import shutil as _shutil

        if _shutil.which("uv"):
            cmd = ["uv", "pip", "install", "--python", sys.executable, "-e", aido_repo, "-q"]
        else:
            cmd = [sys.executable, "-m", "pip", "install", "-e", aido_repo, "-q"]
        result = _sp.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        if result.returncode == 0:
            os.makedirs(os.path.dirname(hash_path), exist_ok=True)
            with open(hash_path, "w") as f:
                f.write(current_hash)
            log.info("cli", msg="  [aido] Dependencies updated successfully")
        else:
            log.info(
                "cli",
                msg=f"  [aido] WARNING: dependency update failed: {result.stderr[:200]}",
            )
    except Exception:  # noqa: BLE001, S110 — dependency refresh must never block CLI startup
        pass  # Never block CLI startup


def _print_smoke_banner(label: str = "aido draft research") -> None:
    """Print smoke mode banner to both stdout and stderr."""
    msg = f"[SMOKE MODE] {label} — no tokens used, no DB writes"
    print(msg, flush=True)  # noqa: T201
    print(msg, file=sys.stderr, flush=True)  # noqa: T201


def _draft_session_file_path():
    from pathlib import Path

    return Path.home() / ".local" / "state" / "aido" / "active-draft-session.json"


def _write_draft_session_file(
    thread_id: str, registry_id: str, guided: bool, smoke: bool = False
) -> None:
    import json as _json
    from datetime import datetime

    path = _draft_session_file_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        _json.dumps(
            {
                "thread_id": thread_id,
                "registry_id": registry_id,
                "status": "in_progress",
                "guided": guided,
                "smoke": smoke,
                "started_at": datetime.now(UTC).isoformat(),
            }
        )
    )
    _sync_draft_session_push()


def _update_draft_session_status(status: str) -> None:
    import json as _json

    path = _draft_session_file_path()
    try:
        data = _json.loads(path.read_text())
        data["status"] = status
        path.write_text(_json.dumps(data))
        _sync_draft_session_push()
    except Exception:  # noqa: BLE001, S110 — session persistence is best-effort
        pass


def _sync_draft_session_pull() -> None:
    """Pull active-draft-session.json from remote if AIDO_SYNC_REMOTE is set."""
    remote = os.environ.get("AIDO_SYNC_REMOTE", "").rstrip("/")
    if not remote:
        return
    try:
        import subprocess as _sp

        dest = _draft_session_file_path()
        dest.parent.mkdir(parents=True, exist_ok=True)
        _sp.run(
            ["rsync", "-az", f"{remote}/active-draft-session.json", str(dest)],
            capture_output=True,
            timeout=10,
            check=False,
        )
    except Exception:  # noqa: BLE001, S110 — session sync is best-effort
        pass


def _sync_draft_session_push() -> None:
    """Push active-draft-session.json to remote if AIDO_SYNC_REMOTE is set."""
    remote = os.environ.get("AIDO_SYNC_REMOTE", "").rstrip("/")
    if not remote:
        return
    try:
        import subprocess as _sp

        src = _draft_session_file_path()
        if not src.exists():
            return
        _sp.run(
            ["rsync", "-az", str(src), f"{remote}/active-draft-session.json"],
            capture_output=True,
            timeout=10,
            check=False,
        )
    except Exception:  # noqa: BLE001, S110 — session sync is best-effort
        pass


def cmd_draft(args: argparse.Namespace) -> None:
    """Interactive research prompt drafting graph ('aido draft' and 'aido draft research')."""
    import json as _json
    from pathlib import Path

    from langgraph.types import Command

    from aido.graphs_guided_research import _DEFAULT_DRAFT_MODEL
    from aido.graphs_prompt_draft import _create_draft_row, _get_next_registry_id

    guided = getattr(args, "draft_command", None) == "research"
    is_tty = sys.stdin.isatty()
    resume_thread = getattr(args, "thread", None)
    resume_json = getattr(args, "resume", None)
    smoke_mode = getattr(args, "smoke", False) or os.environ.get("AIDO_SMOKE", "") == "1"
    prompt_file_arg = getattr(args, "prompt_file", None) if guided else None
    output_arg = getattr(args, "output", None) if guided else None
    verbatim_prompt = ""
    if prompt_file_arg:
        pf = Path(prompt_file_arg)
        if not pf.is_file():
            log.error("cli", msg=f"Prompt file not found: {pf}")
            sys.exit(1)
        verbatim_prompt = pf.read_text(encoding="utf-8")
        if not verbatim_prompt.strip():
            log.error("cli", msg=f"Prompt file is empty: {pf}")
            sys.exit(1)

    if smoke_mode:
        label = "aido draft research" if guided else "aido draft"
        _print_smoke_banner(label)

    if guided:
        from aido.graphs_guided_research import build_guided_research_graph

        graph = build_guided_research_graph()
        if not smoke_mode:
            log.info("cli", msg="=== aido draft research — Guided Research Flow ===\n")
    else:
        from aido.graphs_prompt_draft import build_prompt_draft_graph

        graph = build_prompt_draft_graph()
        if not smoke_mode:
            log.info("cli", msg="=== aido draft — Research Prompt Drafting ===\n")

    # --- Thread ID setup (D6: Layer 2+3 — thread_id = registry_id = row PK) ---
    if resume_thread:
        # Resume existing session
        thread_id = resume_thread
        _sync_draft_session_pull()
    elif smoke_mode:
        # Smoke: use canned thread ID, skip DB allocation
        thread_id = "smoke-R-0"
        _write_draft_session_file(thread_id, thread_id, guided, smoke=True)
    else:
        # New session: pre-allocate registry_id so DB row and thread_id are bound from the start
        project = os.environ.get("AIDO_PROJECT", "aido")
        thread_id = _get_next_registry_id(project)
        seed_query = (getattr(args, "seed", "") or "") if guided else ""
        if not seed_query and prompt_file_arg:
            seed_query = Path(prompt_file_arg).stem
        _create_draft_row(
            thread_id,
            project,
            seed_query,
            prompt_text=verbatim_prompt or None,
        )
        _write_draft_session_file(thread_id, thread_id, guided)

    config = {"configurable": {"thread_id": thread_id}}

    initial_state: dict = {
        "template_text": "",
        "registry_id": thread_id,  # pre-set so load_template_node skips re-allocation
        "role_identity": "",
        "research_questions": "",
        "model_tier": "pro",
        "output_path": "",
        "prompt_text": "",
        "confirmed": False,
        "stub_path": "",
        "smoke_mode": smoke_mode,
        "messages": [],
    }
    if guided:
        seed = getattr(args, "seed", "") or ""
        if not seed and prompt_file_arg:
            seed = Path(prompt_file_arg).stem
        draft_model = getattr(args, "draft_model", _DEFAULT_DRAFT_MODEL)
        initial_state.update(
            {
                "seed": seed,
                "output_path": output_arg or "",
                "draft_text": "",
                "draft_round": 0,
                "draft_model": draft_model,
                "draft_confirmed": False,
                "pending_feedback": "",
                "prompt_file": str(prompt_file_arg) if prompt_file_arg else "",
                "verbatim_prompt": verbatim_prompt,
            }
        )

    # For non-TTY resume, set resume_value from --resume arg
    resume_value: object = None
    if resume_json:
        try:
            resume_value = _json.loads(resume_json)
        except Exception:  # noqa: BLE001 — non-JSON resume state is kept verbatim
            resume_value = resume_json

    while True:
        if resume_value is None:
            result = graph.invoke(initial_state, config)
        else:
            # Propagate smoke_mode on resume so short-circuits stay active
            update = {"smoke_mode": smoke_mode} if smoke_mode else None
            result = graph.invoke(Command(resume=resume_value, update=update), config)
            resume_value = None  # consume once

        state = graph.get_state(config)
        if not state.next:
            # Graph completed
            stub = result.get("stub_path", "")
            if stub:
                log.info("cli", msg=f"\nDraft complete. Stub: {stub}")
            _update_draft_session_status("complete")
            break

        # Graph is interrupted — read interrupt value and prompt user
        interrupt_tasks = state.tasks
        if not interrupt_tasks:
            break

        for task in interrupt_tasks:
            for interrupt_val in getattr(task, "interrupts", []):
                payload = interrupt_val.value if hasattr(interrupt_val, "value") else interrupt_val
                interrupt_type = payload.get("type", "") if isinstance(payload, dict) else ""

                # --- D6: non-TTY interrupt handling ---
                if not is_tty:
                    out = dict(payload) if isinstance(payload, dict) else {"value": payload}
                    out["thread_id"] = thread_id
                    print(f"AIDO_INTERRUPT:{_json.dumps(out)}")  # noqa: T201
                    _update_draft_session_status("interrupted")
                    sys.exit(2)

                # --- TTY: interactive prompt handling ---
                # On Windows, isatty() can return True even with a DEVNULL stdin,
                # so guard every input() call against EOFError and treat it as non-TTY.
                try:
                    if interrupt_type == "draft_prompt":
                        log.info("cli", msg="\n--- Research Prompt Details ---")
                        fields = payload.get("fields", {})
                        answers: dict = {}
                        for field_name, field_info in fields.items():
                            current = field_info.get("current", "")
                            label = field_info.get("label", field_name)
                            hint = field_info.get("hint", "")
                            prompt_str = f"{label}"
                            if current:
                                prompt_str += f" [{current}]"
                            if hint:
                                log.info("cli", msg=f"  ({hint})")
                            user_input = input(f"  {prompt_str}: ").strip()
                            answers[field_name] = user_input or current
                        resume_value = answers

                    elif interrupt_type == "confirm_prompt":
                        log.info("cli", msg="\n" + payload.get("message", "Confirm prompt?"))
                        decision = input("  [confirm/revise]: ").strip().lower()
                        resume_value = decision or "revise"

                    elif interrupt_type == "model_approval":
                        log.info("cli", msg="\n" + payload.get("message", "High-cost model gate."))
                        decision = input("  [continue/abort]: ").strip().lower()
                        if decision == "abort":
                            log.info("cli", msg="Aborted.")
                            _update_draft_session_status("aborted")
                            return
                        resume_value = "continue"

                    elif interrupt_type == "review_draft":
                        draft_text = payload.get("draft_text", "")
                        draft_round = payload.get("draft_round", 1)
                        log.info("cli", msg=f"\n--- Draft Prompt (Round {draft_round}) ---\n")
                        log.info("cli", msg=draft_text)
                        log.info("cli", msg="\n--- End Draft ---\n")
                        feedback = input("  Feedback (blank = confirm): ").strip()
                        resume_value = {"feedback": feedback}

                    else:
                        # Unknown interrupt type — pass through
                        resume_value = "continue"

                except EOFError:
                    # stdin closed (e.g. Windows DEVNULL reporting isatty()=True) —
                    # fall back to the non-TTY interrupt path.
                    # \n clears the prompt that input() already wrote to stdout.
                    out = dict(payload) if isinstance(payload, dict) else {"value": payload}
                    out["thread_id"] = thread_id
                    print(f"\nAIDO_INTERRUPT:{_json.dumps(out)}")  # noqa: T201
                    _update_draft_session_status("interrupted")
                    sys.exit(2)


def cmd_editor(args: argparse.Namespace) -> None:
    """Launch the aido editor web UI for reviewing and editing a markdown doc."""
    import urllib.parse
    import webbrowser

    import uvicorn

    doc_path = getattr(args, "doc_path", None)
    port = getattr(args, "port", 8000)

    base_url = f"http://localhost:{port}"
    url = f"{base_url}/docs/{urllib.parse.quote(doc_path, safe='/')}" if doc_path else base_url

    log.info("cli", msg=f"Starting aido editor on {base_url}")
    webbrowser.open(url)

    uvicorn.run(
        "aido.editor.server:app",
        host="localhost",
        port=port,
        reload=False,
        log_level="warning",
    )


def cmd_validate(args: argparse.Namespace) -> None:
    """Run citation validation on a research doc.

    Default: print the validation report.
    --patch: rewrite the doc in-place with citations annotated.
    --output PATH: write patched doc to a new path.
    """
    from pathlib import Path

    from aido.graphs_citation import build_citation_validation_graph

    doc_path = Path(args.path).resolve()
    if not doc_path.exists():
        log.error("validate", msg=f"File not found: {doc_path}")
        raise SystemExit(1)

    patch_mode = getattr(args, "patch", False)
    output_path = getattr(args, "output", None)
    no_llm = getattr(args, "no_llm", False)
    model = getattr(args, "model", "haiku")

    log.info("validate", msg=f"Validating citations in {doc_path}")

    graph = build_citation_validation_graph()
    result = graph.invoke(
        {
            "doc_path": str(doc_path),
            "patch_mode": patch_mode,
            "no_llm": no_llm,
            "resolution_model": model,
        }
    )

    if result.get("citation_skipped"):
        log.info("validate", msg="No research citations found in document.")
        return

    report = result.get("citation_report", {})
    citations = report.get("citations", [])
    error = report.get("error")

    if error:
        log.error("validate", msg=f"Validation error: {error}")
        raise SystemExit(1)

    # Print report
    passes = sum(1 for c in citations if c.get("status") == "PASS")
    fails = sum(1 for c in citations if c.get("status") == "FAIL")
    nli_issues = sum(1 for c in citations if c.get("status") == "NLI")
    log.info(
        "validate",
        msg=f"\nCitation Report: {len(citations)} total — {passes}P {fails}F {nli_issues}NLI",
    )

    for c in citations:
        status = c.get("status", "?")
        ref = c.get("ref", "")
        note = c.get("note", "")
        icon = {"PASS": "✅", "FAIL": "❌", "NLI": "⚠️"}.get(status, "?")
        line = f"  {icon} [{status}] {ref}"
        if note:
            line += f"\n       {note}"
        log.info("validate", msg=line)

    # Write output
    resolved = result.get("resolved_text", "")
    if resolved and output_path:
        out = Path(output_path)
        out.write_text(resolved, encoding="utf-8")
        log.info("validate", msg=f"\nPatched document written to {out}")
    elif resolved and patch_mode:
        log.info("validate", msg=f"\nDocument patched in-place: {doc_path}")


def cmd_db_setup(args: argparse.Namespace) -> None:
    """Run the aido DB setup wizard (install Postgres, create role/DB, write DSN)."""
    from aido.db_setup import setup_db

    dsn = getattr(args, "dsn", None)
    rc = setup_db(dsn=dsn)
    if rc != 0:
        raise SystemExit(rc)


def cmd_db_migrate(args: argparse.Namespace) -> None:
    """Run `alembic upgrade head` against the configured DB backend."""
    from aido.db_setup import migrate_db

    migrate_db(standalone=getattr(args, "standalone", False))


def cmd_db_bootstrap(args: argparse.Namespace) -> None:
    """Provision substrate domains once with the configured admin DSN."""
    from aido.substrate_domains import bootstrap_substrate

    bootstrap_substrate()


def cmd_db_migrate_legacy(args: argparse.Namespace) -> None:
    """One-shot idempotent backfill of the legacy ~/.aido stores into the substrate.

    Migrates reflection.db (SQL rows) + the durable ~/.aido file stores (T-03).
    """
    import os

    from aido.db_engine import get_engine
    from aido.migrations.data_migrator import migrate_all, migrate_file_stores
    from aido.substrate_domains import describe_target

    source = getattr(args, "source", None) or os.path.expanduser("~/.aido/reflection.db")
    engine = get_engine()
    if engine.dialect.name != "postgresql":
        # Refuse to "migrate" into SQLite — that is the fallback we are retiring, and a
        # silent SQLite target would read as success while migrating nothing real.
        print(  # noqa: T201
            "[Error] migrate-legacy targets the Postgres substrate, but the runtime engine "
            f"is {engine.dialect.name}. Set {platform_env_name('DATABASE_URL')} to the substrate.",
            file=sys.stderr,
        )
        raise SystemExit(1)
    print(f"  Source: {source}")  # noqa: T201
    print(f"  Target: {describe_target(str(engine.url))}")  # noqa: T201  (credential-safe)
    report = migrate_all(source, engine)
    print(report.summary())  # noqa: T201
    # T-03: also backfill the durable ~/.aido file stores (upsert-safe, idempotent).
    file_report = migrate_file_stores()
    print(file_report.summary())  # noqa: T201


def cmd_db_export(args: argparse.Namespace) -> None:
    """Export DB tables to data/*.jsonl for git-based cross-machine sync."""
    from aido.db_sync import export_all

    project_root = getattr(args, "project_root", None)
    counts = export_all(project_root=project_root)
    for table, n in counts.items():
        log.info("cli", msg=f"  {table}: {n} new rows exported")


def cmd_db_import(args: argparse.Namespace) -> None:
    """Import data/*.jsonl into local DB (upsert, idempotent)."""
    from aido.db_sync import import_all

    project_root = getattr(args, "project_root", None)
    counts = import_all(project_root=project_root)
    for table, n in counts.items():
        log.info("cli", msg=f"  {table}: {n} rows upserted")


def _analyzer_store(args: argparse.Namespace):
    """Get the intentionally injectable analyzer storage adapter for CLI handlers.

    Phase 5 keeps triage storage-agnostic; a follow-up owns the live substrate
    adapter.  Keeping this seam explicit lets the CLI remain a thin action layer
    and avoids quietly inventing a second persistence path here.
    """
    store = getattr(args, "analyzer_store", None)
    if store is None:
        raise ValueError("analyzer CLI storage adapter is not configured")
    return store


def cmd_analyzer_queue(args: argparse.Namespace) -> None:
    """List score-ordered recommendations that are still visible to triage."""
    from aido.analyzer.recommendations import queue_recommendations

    queued = queue_recommendations(_analyzer_store(args).list_recommendations())
    for recommendation in queued:
        print(  # noqa: T201
            f"{recommendation.rec_id}\t{recommendation.priority_score:.3f}\t"
            f"{recommendation.triage_state}\t{recommendation.title}"
        )


def cmd_analyzer_show(args: argparse.Namespace) -> None:
    """Display one recommendation and its linked raw evidence."""
    from aido.analyzer.triage import render_evidence_packet

    store = _analyzer_store(args)
    recommendation = store.get_recommendation(args.rec_id)
    print(render_evidence_packet(recommendation, store.list_findings(args.rec_id)))  # noqa: T201


def cmd_analyzer_accept(args: argparse.Namespace) -> None:
    """Apply the explicit human accept action, then persist its result through the store."""
    from aido.analyzer.triage import accept_recommendation, run_bd

    store = _analyzer_store(args)
    result = accept_recommendation(
        store.get_recommendation(args.rec_id),
        store.list_findings(args.rec_id),
        bd_runner=getattr(args, "bd_runner", run_bd),
    )
    store.save_recommendation(result.recommendation)
    store.save_label(result.label)
    print(result.recommendation.bd_ref)  # noqa: T201


def cmd_analyzer_reject(args: argparse.Namespace) -> None:
    """Apply the explicit human reject action and persist its calibration label."""
    from aido.analyzer.triage import reject_recommendation

    store = _analyzer_store(args)
    result = reject_recommendation(store.get_recommendation(args.rec_id))
    store.save_recommendation(result.recommendation)
    store.save_label(result.label)
    print(result.recommendation.rec_id)  # noqa: T201


def cmd_next(args: argparse.Namespace) -> None:
    """Print pending doc_feedback rows to stdout for CC session /next integration."""
    from aido.editor.db import get_all_pending_feedback

    rows = get_all_pending_feedback()
    for row in sorted(rows, key=lambda r: r.get("created_at") or ""):
        doc_path = row.get("doc_path", "")
        comment = row.get("comment", "")
        line_start = row.get("line_start")
        line_end = row.get("line_end")
        if line_start is not None:
            loc = f"line {line_start}–{line_end}:" if line_end else f"line {line_start}:"
        else:
            loc = "general:"
        print(f"[{doc_path}] {loc} {comment}")  # noqa: T201


def _force_utf8_output() -> None:
    """Reconfigure stdout/stderr to UTF-8 so non-cp1252 glyphs (e.g. the '→' in
    subcommand help text) don't crash on the legacy Windows console.

    No-op when a stream lacks ``reconfigure`` (e.g. a replaced buffer under test
    capture) or when reconfiguration is rejected.
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(encoding="utf-8", errors="replace")
        except (ValueError, OSError):
            pass


def main() -> None:
    _force_utf8_output()

    import warnings

    warnings.filterwarnings("ignore", message="urllib3.*doesn't match a supported version")
    warnings.filterwarnings("ignore", message="Core Pydantic V1 functionality.*Python 3\\.14")

    load_dotenv()

    from aido.arch_guard import check_arch_or_exit

    check_arch_or_exit()
    _check_deps_and_auto_update()

    # Set project root for CLI backends
    # __file__ = src/aido/cli.py
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    os.environ.setdefault("AIDO_PROJECT_ROOT", project_root)

    from aido.__version__ import version_info

    parser = argparse.ArgumentParser(
        prog="aido",
        description="Aido — AI Development Orchestrator",
    )
    parser.add_argument("--version", action="version", version=version_info())
    log_group = parser.add_mutually_exclusive_group()
    log_group.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        default=False,
        help="Verbose output: show DEBUG-level structured log events",
    )
    log_group.add_argument(
        "--quiet",
        "-q",
        action="store_true",
        default=False,
        help="Quiet output: suppress WARNING, show ERROR+ only",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    import importlib.util

    if importlib.util.find_spec("aido.canonical_vendor") is not None:
        p_vendor = subparsers.add_parser(
            "canonical-vendor", help="Update or verify exact bundled canonical resources"
        )
        vendor_sub = p_vendor.add_subparsers(dest="canonical_vendor_command", required=True)
        p_vendor_update = vendor_sub.add_parser(
            "update", help="Vendor the configured Git ref into source"
        )
        p_vendor_update.set_defaults(func=_cmd_canonical_vendor)
        p_vendor_check = vendor_sub.add_parser(
            "check", help="Verify vendored resources at the locked OID"
        )
        p_vendor_check.add_argument(
            "--locked", action="store_true", required=True, help="Verify the authoritative lock"
        )
        p_vendor_check.set_defaults(func=_cmd_canonical_vendor)
        p_vendor_freshness = vendor_sub.add_parser(
            "freshness", help="Compare a moving permitted ref to the lock without writing"
        )
        p_vendor_freshness.add_argument(
            "--ref", default=None, help="Permitted fully qualified Git ref"
        )
        p_vendor_freshness.set_defaults(func=_cmd_canonical_vendor)

    # research (simple graph — Claude-only with Gemini web search)
    p_research = subparsers.add_parser("research", help="Research a topic (auto-depth or manual)")
    p_research.add_argument(
        "prompt",
        nargs="?",
        default="",
        help="Research topic (required for new research). "
        "With --refine: optional steering prompt for refinement direction",
    )
    p_research.add_argument(
        "--depth",
        "-d",
        default=None,
        help="Research depth: q/quick, n/normal, d/deep (auto-detected if omitted)",
    )
    p_research.add_argument(
        "--custom",
        "-c",
        default=None,
        help="Custom config overrides, e.g. 'c:o,g:3fm,r:3'. "
        "Keys: c=claude (h/s/o), g=gemini (f/p/3f/3fm/3fh/3p/3pm/3ph), "
        "r=rounds, t=thinking (low/medium/high). "
        "Model IDs must be valid — run 'aido research \"example query\" -c g:invalid' to see full list.",
    )
    p_research.add_argument(
        "--config",
        default=None,
        help="Path to YAML config file (overrides depth-based auto-selection)",
    )
    p_research.add_argument(
        "--jira", default=None, help="Jira issue key to append findings to (e.g., PROJ-1)"
    )
    p_research.add_argument("--loops", type=int, default=None, help="Override auto-detected rounds")
    p_research.add_argument(
        "--report",
        default=None,
        help="Path to research report. Without --refine: explicit output path. "
        "With --refine: input file to extend (required)",
    )
    p_research.add_argument(
        "--refine",
        action="store_true",
        help="Refine an existing report (requires --report). "
        "Loads the report, analyzes for gaps, researches to fill them, "
        "and merges new findings. The positional query argument becomes "
        "an optional steering prompt for the refinement direction",
    )
    p_research.add_argument(
        "--output",
        default=None,
        help="Output path override for --refine mode (default: overwrite input file, "
        "old version preserved in git history)",
    )
    p_research.add_argument(
        "--claims-file",
        dest="claims_file",
        default=None,
        metavar="PATH",
        help="Path to a citation validation JSON report (from 'aido validate' or "
        "verify-research-citations.py). When provided with --refine, feeds specific "
        "FAIL/WARN citations as a structured gap list into refine_analysis_node instead "
        "of auto-discovering gaps. Accepts DocReport format (has 'docs' key) or "
        "simplified citation_report format (has 'citations' key).",
    )
    p_research.add_argument(
        "--thinking",
        "-t",
        choices=["minimal", "low", "medium", "high"],
        default=None,
        help="Gemini 3.x thinking level override (auto-set from depth if omitted)",
    )
    p_research.add_argument(
        "--claude-effort",
        choices=["low", "medium", "high", "max"],
        default=None,
        help="Override Claude effort for ALL nodes (overrides per-node YAML config)",
    )
    p_research.add_argument(
        "--mode",
        choices=[MODE_SOLO, MODE_DUAL],
        default=None,
        help="Research mode: solo or dual (default from YAML config)",
    )
    p_research.add_argument(
        "--raw",
        action="store_true",
        help="Raw mode: skip prompt crafting (forces craft_prompt=none)",
    )
    p_research.add_argument(
        "--approved",
        action="store_true",
        help="Pre-approved prompt: skip loop-1 prompt crafting (gap analysis crafting on loop 2+ unaffected)",
    )
    p_research.add_argument(
        "--citations",
        choices=["off", "standard", "strict"],
        default=None,
        help="Citation mode: off (no citations), standard (encouraged), strict (required with [UNSOURCED])",
    )
    p_research.add_argument(
        "--test",
        action="store_true",
        help="Test mode: pause after every node for manual inspection and debugging",
    )
    p_research.add_argument(
        "--no-monitor",
        action="store_true",
        default=False,
        help="Disable built-in graph monitoring (enabled by default)",
    )
    p_research.add_argument(
        "--skip",
        action="append",
        default=[],
        choices=["verify_and_remediate_node", "convergence_node"],
        help=(
            "Skip a graph node for this run (repeatable). "
            "Equivalent to setting the node's depth-config block to enabled=false, "
            "but per-invocation."
        ),
    )
    p_research.add_argument(
        "--craft",
        choices=["none", "brief", "dual"],
        default=None,
        help="Prompt crafting mode (default: from config)",
    )
    p_research.add_argument(
        "--foreground",
        action="store_true",
        help="Run synchronously in the foreground instead of auto-detaching to background",
    )
    p_research.add_argument(
        "--detached",
        action="store_true",
        help=argparse.SUPPRESS,  # internal sentinel set by auto-detach re-exec
    )
    p_research.add_argument(
        "--registry-id",
        default="",
        dest="registry_id",
        help=argparse.SUPPRESS,  # pre-allocated R-N passed from parent to detached child
    )
    p_research.add_argument(
        "--register-only",
        action="store_true",
        dest="register_only",
        help="Register the stub doc in the DB and write its R-N into the file; do not run research",
    )
    p_research.add_argument(
        "--smoke",
        action="store_true",
        help="Smoke mode: stub all LLM calls, exercise graph path (no tokens used)",
    )
    p_research.add_argument(
        "--stub",
        default=None,
        metavar="PATH",
        help="Stub file path (used with --smoke to fill sections with canned content)",
    )
    from aido.aido_config import PROFILE_CONFIG_NAMES

    p_research.add_argument(
        "--profile",
        choices=tuple(PROFILE_CONFIG_NAMES),
        default=None,
        help="Override machine profile (skips auto-detection; still gates on contradiction)",
    )
    p_research.set_defaults(func=cmd_research)

    # draft (interactive prompt drafting graph + optional research execution)
    p_draft = subparsers.add_parser(
        "draft",
        help="Interactively draft a research prompt and create a stub file",
    )
    p_draft.add_argument(
        "--thread",
        default=None,
        metavar="THREAD_ID",
        help="Resume an interrupted session by thread ID (e.g., aido-R-28)",
    )
    p_draft.add_argument(
        "--resume",
        default=None,
        metavar="JSON",
        help="JSON-encoded resume value for non-TTY mode (used with --thread)",
    )
    p_draft.add_argument(
        "--smoke",
        action="store_true",
        help="Smoke mode: stub all LLM/DB calls, exercise full graph (no tokens used)",
    )
    draft_sub = p_draft.add_subparsers(dest="draft_command")
    p_draft_research = draft_sub.add_parser(
        "research",
        help="Draft a research prompt with LLM assistance then finalize for aido research",
    )
    p_draft_research.add_argument(
        "seed",
        nargs="?",
        default="",
        metavar="SEED",
        help='Short topic description used to generate the full prompt (e.g., "web extraction tools 2026")',
    )
    p_draft_research.add_argument(
        "--thread",
        default=None,
        metavar="THREAD_ID",
        help="Resume an interrupted session by thread ID (e.g., aido-R-28)",
    )
    p_draft_research.add_argument(
        "--resume",
        default=None,
        metavar="JSON",
        help="JSON-encoded resume value for non-TTY mode (used with --thread)",
    )
    p_draft_research.add_argument(
        "--draft-model",
        default="sonnet",
        metavar="MODEL",
        dest="draft_model",
        help="Model for LLM draft generation (default: sonnet)",
    )
    p_draft_research.add_argument(
        "--prompt-file",
        default=None,
        metavar="PATH",
        dest="prompt_file",
        help="Register a hand-authored research prompt file verbatim without LLM expansion",
    )
    p_draft_research.add_argument(
        "--output",
        default=None,
        metavar="PATH",
        help="Target path for the created research draft stub",
    )
    p_draft_research.add_argument(
        "--smoke",
        action="store_true",
        help="Smoke mode: stub all LLM/DB calls, exercise full graph (no tokens used)",
    )
    p_draft.set_defaults(func=cmd_draft)

    # review
    p_review = subparsers.add_parser("review", help="Review current code changes")
    p_review.add_argument("query", nargs="?", default=None, help="Optional review focus")
    p_review.add_argument(
        "--jira", default=None, help="Jira issue key to post review to (e.g., PROJ-1)"
    )
    p_review.add_argument(
        "--loops", type=int, default=1, help="Number of iterative review loops (default: 1)"
    )
    p_review.add_argument(
        "--depth",
        "-d",
        default=None,
        help="Depth preset (quick/normal/deep) — controls Claude model",
    )
    p_review.add_argument(
        "--config", default=None, help="YAML config file for graph settings (models, timeouts)"
    )
    p_review.set_defaults(func=cmd_review)

    # build
    p_build = subparsers.add_parser("build", help="Build all targets (Rust, WASM, Web, Python)")
    p_build.add_argument(
        "--target",
        choices=["all", "rust", "wasm", "web", "python"],
        default="all",
        help="Build target (default: all)",
    )
    p_build.set_defaults(func=cmd_build)

    # tests
    p_tests = subparsers.add_parser("tests", help="Run tests (Rust, Python, Browser)")
    p_tests.add_argument(
        "--target",
        choices=["all", "rust", "python", "browser"],
        default="all",
        help="Test target (default: all)",
    )
    p_tests.add_argument(
        "--jira", default=None, help="Jira issue key to post test results to (e.g., PROJ-1)"
    )
    p_tests.set_defaults(func=cmd_test_suite)

    # fix (parallel diagnosis + human gates)
    p_fix = subparsers.add_parser(
        "fix",
        help="Diagnose and fix a bug (parallel diagnosis → approve → fix → verify → PR)",
    )
    p_fix.add_argument("bug", help="Bug description")
    p_fix.add_argument("--jira", required=True, help="Jira issue key (e.g., PROJ-1)")
    p_fix.add_argument(
        "--depth",
        "-d",
        default=None,
        help="Depth preset (quick/normal/deep) — controls Claude model",
    )
    p_fix.add_argument(
        "--config", default=None, help="YAML config file for graph settings (models, timeouts)"
    )
    p_fix.set_defaults(func=cmd_fix)

    # implement (with human gates)
    p_impl = subparsers.add_parser(
        "implement",
        help="Implement a feature (plan → approve → code → simplify → UAT → PR)",
    )
    p_impl.add_argument("spec", help="Feature spec description")
    p_impl.add_argument("--jira", required=True, help="Jira issue key (e.g., PROJ-1)")
    p_impl.add_argument(
        "--no-branch",
        action="store_true",
        help="Commit directly to mvp (for docs, tooling, markdown)",
    )
    p_impl.add_argument(
        "--skip-research", action="store_true", help="Skip pre-plan research (for simple changes)"
    )
    p_impl.add_argument(
        "--depth",
        "-d",
        default=None,
        help="Depth preset (quick/normal/deep) — controls Claude model",
    )
    p_impl.add_argument(
        "--config", default=None, help="YAML config file for graph settings (models, timeouts)"
    )
    p_impl.set_defaults(func=cmd_implement)

    # resume (continue interrupted workflow)
    p_resume = subparsers.add_parser("resume", help="Resume an interrupted workflow")
    p_resume.add_argument("thread_id", help="Thread ID from the interrupted workflow")
    p_resume.add_argument("decision", help="Your decision (approve/reject/revise/continue)")
    p_resume.add_argument(
        "--type",
        choices=["implement", "fix", "research", "review", "go"],
        default="implement",
        help="Workflow type to resume (default: implement)",
    )
    p_resume.add_argument(
        "--stubs",
        action="store_true",
        help="go only: resume with the stub flow nodes (for a run started with aido go --stubs)",
    )
    p_resume.add_argument(
        "--replay",
        default=None,
        metavar="NODE",
        help="Re-run a specific node with its saved input state",
    )
    p_resume.add_argument(
        "--skip",
        default=None,
        metavar="NODE",
        help="Skip a node and continue past it (uses saved output if available)",
    )
    p_resume.add_argument(
        "--restore",
        default=None,
        metavar="NODE",
        help="Restore checkpoint to a saved snapshot (rewind graph to that node)",
    )
    p_resume.set_defaults(func=cmd_resume)

    # pause (request graceful or hard pause for a running thread)
    p_pause = subparsers.add_parser("pause", help="Pause a running graph execution")
    p_pause.add_argument("thread_id", help="Thread ID to pause")
    p_pause.add_argument(
        "--force", action="store_true", help="Hard abort — send SIGTERM instead of graceful pause"
    )
    p_pause.set_defaults(func=cmd_pause)

    # snapshots (list local node I/O and checkpoint history)
    p_snaps = subparsers.add_parser("snapshots", help="List snapshots for a thread")
    p_snaps.add_argument("thread_id", help="Thread ID to inspect")
    p_snaps.add_argument(
        "--type",
        choices=["implement", "fix", "research", "review", "go"],
        default="research",
        help="Workflow type used to decode checkpoint history (default: research)",
    )
    p_snaps.set_defaults(func=cmd_snapshots)

    # status (show running graph progress)
    p_status = subparsers.add_parser("status", help="Show progress of running aido executions")
    p_status.set_defaults(func=cmd_status)

    # progress (structured event log viewer)
    p_progress = subparsers.add_parser("progress", help="Show structured progress events for a run")
    p_progress.add_argument(
        "run_id", nargs="?", default=None, help="Run thread ID (default: active run)"
    )
    p_progress.add_argument(
        "--follow", "-f", action="store_true", help="Follow events in real-time"
    )
    p_progress.set_defaults(func=cmd_progress)

    # usage (token usage aggregation)
    p_usage = subparsers.add_parser("usage", help="Show token usage from run logs")
    p_usage.add_argument(
        "--days", type=int, default=0, help="Only show runs from the last N days (0 = all)"
    )
    p_usage.add_argument("--by-model", action="store_true", help="Show per-model breakdown")
    p_usage.add_argument("--runs", action="store_true", help="Show per-run breakdown")
    p_usage.set_defaults(func=cmd_usage)

    # telemetry (CLI call pattern analysis)
    p_telemetry = subparsers.add_parser(
        "telemetry", help="Summarize CLI call success/failure telemetry"
    )
    p_telemetry.add_argument(
        "--days", type=int, default=7, help="Show data from last N days (0 = all, default 7)"
    )
    p_telemetry.set_defaults(func=cmd_telemetry)

    # quota (Gemini CLI quota check)
    p_quota = subparsers.add_parser("quota", help="Show remaining Gemini quota")
    p_quota.set_defaults(func=cmd_quota)

    # models (TASK-0 T-06 — pinned-vs-latest model currency, per family)
    p_models = subparsers.add_parser(
        "models", help="Show Claude model currency: env-pinned vs latest seen, per family"
    )
    p_models.set_defaults(func=cmd_models)

    # estimates (token-based cost estimates — not actual billing, see aido spend)
    p_costs = subparsers.add_parser(
        "estimates", help="Show token-based cost ESTIMATES (see 'aido spend' for actual billing)"
    )
    p_costs.add_argument("--thread", default=None, help="Filter by thread ID")
    p_costs.add_argument("--days", type=int, default=30, help="Look back N days (default: 30)")
    p_costs.set_defaults(func=cmd_costs)

    # prune (checkpoint DB cleanup)
    p_prune = subparsers.add_parser("prune", help="Prune old checkpoint data from SQLite DB")
    p_prune.add_argument(
        "--older-than",
        type=int,
        default=None,
        dest="older_than",
        metavar="DAYS",
        help="Prune threads whose last checkpoint is older than DAYS days (default when no flags: 30)",
    )
    p_prune.add_argument(
        "--keep",
        type=int,
        default=None,
        metavar="N",
        help="Keep the N most recent run threads and prune the rest",
    )
    p_prune.add_argument(
        "--dry-run", action="store_true", help="Show what would be pruned without deleting"
    )
    p_prune.set_defaults(func=cmd_prune)

    # hot-config (mid-run config overrides)
    p_hotcfg = subparsers.add_parser(
        "hot-config", help="Set/clear hot config overrides for a running thread"
    )
    p_hotcfg.add_argument("thread_id", help="Thread ID of the running graph")
    p_hotcfg.add_argument(
        "overrides", nargs="*", help="Key=value pairs (e.g. synthesis_call_s=1800)"
    )
    p_hotcfg.add_argument(
        "--clear", action="store_true", help="Clear all overrides for this thread"
    )
    p_hotcfg.add_argument(
        "--show", action="store_true", help="Show current overrides for this thread"
    )
    p_hotcfg.set_defaults(func=cmd_hot_config)

    # reflect (view/manage reflection proposals)
    p_reflect = subparsers.add_parser("reflect", help="View and manage reflection proposals")
    reflect_sub = p_reflect.add_subparsers(dest="reflect_cmd")

    log_p = reflect_sub.add_parser("log", help="View audit trail")
    log_p.add_argument("--level", help="Filter by level (L1, L2, L3, L4)")
    log_p.add_argument("--run", help="Filter by run ID")
    log_p.add_argument("--last", type=int, default=20, help="Number of entries")

    reflect_sub.add_parser("pending", help="View pending proposals")

    approve_p = reflect_sub.add_parser("approve", help="Approve a pending proposal")
    approve_p.add_argument("id", type=int, help="Proposal ID")

    reject_p = reflect_sub.add_parser("reject", help="Reject a pending proposal")
    reject_p.add_argument("id", type=int, help="Proposal ID")
    reject_p.add_argument("--reason", default="", help="Rejection reason")

    experience_p = reflect_sub.add_parser("experience", help="View experience bank")
    experience_p.add_argument("--graph-type", help="Filter by graph type")
    experience_p.add_argument("--search", help="FTS5 text search")
    experience_p.add_argument("--last", type=int, default=20)

    history_p = reflect_sub.add_parser("history", help="Run metrics history")
    history_p.add_argument("--graph-type", help="Filter by graph type")
    history_p.add_argument("--last", type=int, default=20)

    review_p = reflect_sub.add_parser("review", help="Review changes from a specific run")
    review_p.add_argument("run_id", help="Run/thread ID")

    p_reflect.set_defaults(func=cmd_reflect)

    # meta (full SDLC pipeline)
    # spend (ACTUAL user-reported billing — distinct from aido estimates)
    p_spend = subparsers.add_parser(
        "spend", help="Record ACTUAL Gemini API spend from billing dashboard (not estimates)"
    )
    spend_sub = p_spend.add_subparsers(dest="spend_cmd")

    p_spend_gemini = spend_sub.add_parser(
        "gemini",
        help="Show platform Gemini usage using AIDO_PLATFORM_API_URL and AIDO_PLATFORM_API_KEY by default",
    )
    p_spend_gemini.add_argument(
        "--year-month",
        default=None,
        metavar="YYYY-MM",
        help="Month to query (default: current month)",
    )
    p_spend_gemini.set_defaults(func=cmd_spend_gemini)

    p_spend.add_argument(
        "amount",
        nargs="?",
        default=None,
        help="Current total spend in USD from billing dashboard (e.g., 8.43)",
    )
    p_spend.add_argument("--note", default=None, help="Optional note")
    p_spend.set_defaults(func=cmd_spend)

    # go (full SDLC pipeline)
    p_go = subparsers.add_parser(
        "go", help="Full SDLC pipeline (research → plan → implement → verify → review → PR)"
    )
    p_go.add_argument("spec", help="What to implement")
    p_go_id = p_go.add_mutually_exclusive_group()
    p_go_id.add_argument("--jira", help="Jira issue key (e.g., PROJ-1)")
    p_go_id.add_argument("--task-id", help="Generic task identifier (e.g., TASK-0, deploy-site)")
    p_go_id.add_argument(
        "--no-tracker",
        action="store_true",
        help="Run without any task tracker (auto-generates task ID from spec)",
    )
    p_go.add_argument(
        "--mode",
        default="interactive",
        choices=["interactive", "ci", "smoke", "yolo"],
        help="Run mode (controls gates and verification)",
    )
    p_go.add_argument(
        "--complexity",
        default=None,
        choices=["simple", "medium", "complex"],
        help="Override auto-detected complexity",
    )
    p_go.add_argument(
        "--depth", "-d", default="normal", help="Research depth (quick/normal/thorough/deep)"
    )
    p_go.add_argument(
        "--from",
        dest="start_from",
        default=None,
        choices=["intake", "research", "plan", "implement", "verify", "review", "pr"],
        help="Start from a specific phase (skip earlier phases)",
    )
    p_go.add_argument(
        "--to",
        dest="stop_after",
        default=None,
        choices=["research", "plan", "implement", "verify", "review", "pr", "reflect"],
        help="Stop after a specific phase (skip later phases)",
    )
    p_go.add_argument(
        "--stubs", action="store_true", help="Use stub flow nodes (for testing graph topology)"
    )
    p_go.add_argument(
        "--config",
        "-c",
        default=None,
        help="Path to go config YAML (default: configs/go_default.yaml)",
    )
    p_go.add_argument(
        "--base-branch", default=None, help="Target branch for PRs (default: main, or from config)"
    )
    p_go.add_argument(
        "--stack",
        default=None,
        choices=["rust", "node", "python", "auto"],
        help="Override auto-detected project stack (useful for scaffolding tasks)",
    )
    p_go.add_argument(
        "--research-config",
        default=None,
        metavar="PATH",
        help="Path to research config YAML for go graph research node (overrides config file setting)",
    )
    p_go.add_argument(
        "--no-gemini",
        action="store_true",
        help="Skip Gemini in all graph nodes (same effect as quota-exhausted path)",
    )
    p_go.set_defaults(func=cmd_go)

    # queue (research run queue)
    p_queue = subparsers.add_parser("queue", help="Manage research run queue")
    q_sub = p_queue.add_subparsers(dest="queue_command", required=True)

    q_add = q_sub.add_parser("add", help="Add a research run to the queue")
    q_add.add_argument("prompt", help="Research topic")
    q_add.add_argument("--depth", "-d", default="normal", help="Research depth")
    q_add.add_argument("--config", default=None, help="Explicit config file")
    q_add.add_argument("--output", default=None, help="Explicit output path")

    q_sub.add_parser("status", help="Show queue status")

    q_start = q_sub.add_parser("start", help="Process the queue")
    q_start.add_argument(
        "--parallel", "-p", type=int, default=1, help="Max concurrent runs (default: 1)"
    )

    q_remove = q_sub.add_parser("remove", help="Remove a pending run")
    q_remove.add_argument("run_id", type=int, help="Run ID to remove")

    q_sub.add_parser("clean", help="Remove completed run specs")

    p_queue.set_defaults(func=cmd_queue)

    try:
        from aido.cmd_auto_flow import cmd_auto_flow_queue
    except ImportError:
        cmd_auto_flow_queue = None

    if cmd_auto_flow_queue is not None:
        p_auto_flow = subparsers.add_parser(
            "auto-flow", help="Inspect the staged autonomous-work queue"
        )
        auto_flow_sub = p_auto_flow.add_subparsers(dest="auto_flow_command", required=True)
        p_auto_flow_queue = auto_flow_sub.add_parser(
            "queue", help="Render the authoritative read-only staged queue"
        )
        p_auto_flow_queue.set_defaults(func=cmd_auto_flow_queue)

    # ping (backend connectivity test)
    p_ping = subparsers.add_parser("ping", help="Test CLI backend connectivity")
    p_ping.set_defaults(func=cmd_test_backends)

    def cmd_self_update(_args):
        """Force reinstall aido from source to sync dependencies."""
        import shutil as _shutil
        import subprocess as _sp

        aido_repo = _get_aido_repo()
        log.info("cli", msg=f"Reinstalling aido from {aido_repo}...")
        if _shutil.which("uv"):
            cmd = ["uv", "pip", "install", "--python", sys.executable, "-e", aido_repo]
        else:
            cmd = [sys.executable, "-m", "pip", "install", "-e", aido_repo]
        result = _sp.run(
            cmd,
            timeout=120,
            check=False,
        )
        if result.returncode == 0:
            # Update hash
            import hashlib
            import tomllib

            pyproject_path = os.path.join(aido_repo, "pyproject.toml")
            with open(pyproject_path, "rb") as f:
                data = tomllib.load(f)
            deps = sorted(data.get("project", {}).get("dependencies", []))
            current_hash = hashlib.sha256("\n".join(deps).encode()).hexdigest()[:16]
            hash_path = os.path.join(_aido_data_dir(), "deps_hash")
            os.makedirs(os.path.dirname(hash_path), exist_ok=True)
            with open(hash_path, "w") as f:
                f.write(current_hash)
            log.info("cli", msg="Done — dependencies synced.")
        else:
            log.error("cli_error", msg="Update failed.")
            raise SystemExit(1)

    p_update = subparsers.add_parser("self-update", help="Reinstall aido to sync dependencies")
    p_update.set_defaults(func=cmd_self_update)

    # editor (local web UI for reviewing/editing markdown docs)
    p_editor = subparsers.add_parser(
        "editor",
        help="Launch local web editor for reviewing and editing a markdown doc",
    )
    p_editor.add_argument(
        "doc_path",
        nargs="?",
        default=None,
        help="Path to the markdown file to open (optional — can browse from Document List)",
    )
    p_editor.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Port to listen on (default: 8000)",
    )
    p_editor.epilog = (
        "The optional read-only usage database is set with AIDO_PLATFORM_DB_PATH "
        "when using the default platform.env_prefix."
    )
    p_editor.set_defaults(func=cmd_editor)

    p_db = subparsers.add_parser(
        "db",
        help="DB setup, substrate bootstrap, migration, and sync",
        epilog="Shared PostgreSQL uses AIDO_PLATFORM_DATABASE_URL and AIDO_PLATFORM_ADMIN_DATABASE_URL "
        "with the default platform.env_prefix.",
    )
    db_sub = p_db.add_subparsers(dest="db_command", required=True)

    p_db_setup = db_sub.add_parser(
        "setup",
        help="One-time DB setup wizard (installs Postgres locally or configures remote DSN)",
    )
    p_db_setup.add_argument(
        "--dsn",
        default=None,
        help="Use an external DB connection string (skips local Postgres install)",
    )
    p_db_setup.set_defaults(func=cmd_db_setup)

    p_db_migrate = db_sub.add_parser(
        "migrate",
        help="Run `alembic upgrade head` against the configured DB backend",
    )
    p_db_migrate.set_defaults(func=cmd_db_migrate)
    p_db_migrate.add_argument(
        "--standalone",
        action="store_true",
        help="Provision the PostgreSQL database selected by AIDO_DB_DSN",
    )

    p_db_bootstrap = db_sub.add_parser(
        "bootstrap",
        help="One-time idempotent substrate provisioning (admin DSN); run before `db migrate` on a new environment",
    )
    p_db_bootstrap.set_defaults(func=cmd_db_bootstrap)

    p_db_migrate_legacy = db_sub.add_parser(
        "migrate-legacy",
        help="One-shot idempotent copy of legacy ~/.aido/reflection.db rows into the substrate",
    )
    p_db_migrate_legacy.add_argument(
        "--source",
        default=None,
        help="Path to the legacy SQLite reflection.db (default: ~/.aido/reflection.db)",
    )
    p_db_migrate_legacy.set_defaults(func=cmd_db_migrate_legacy)

    p_db_export = db_sub.add_parser("export", help="Export DB tables to data/*.jsonl")
    p_db_export.add_argument(
        "--project-root",
        dest="project_root",
        default=None,
        help="Filter by project root (exports only rows for that project)",
    )
    p_db_export.set_defaults(func=cmd_db_export)

    p_db_import = db_sub.add_parser("import", help="Import data/*.jsonl into local DB")
    p_db_import.add_argument(
        "--project-root",
        dest="project_root",
        default=None,
        help="Filter by project root (imports only rows for that project)",
    )
    p_db_import.set_defaults(func=cmd_db_import)

    p_analyzer = subparsers.add_parser(
        "analyzer",
        help="Review analyzer recommendations and promote human-accepted work to Beads",
    )
    analyzer_sub = p_analyzer.add_subparsers(dest="analyzer_command", required=True)

    p_analyzer_queue = analyzer_sub.add_parser(
        "queue", help="List score-ordered recommendations visible to triage"
    )
    p_analyzer_queue.set_defaults(func=cmd_analyzer_queue)

    p_analyzer_show = analyzer_sub.add_parser(
        "show", help="Display one recommendation with its linked evidence"
    )
    p_analyzer_show.add_argument("rec_id", help="Analyzer recommendation ID")
    p_analyzer_show.set_defaults(func=cmd_analyzer_show)

    p_analyzer_accept = analyzer_sub.add_parser(
        "accept", help="Human-accept and promote a recommendation to Beads"
    )
    p_analyzer_accept.add_argument("rec_id", help="Analyzer recommendation ID")
    p_analyzer_accept.set_defaults(func=cmd_analyzer_accept)

    p_analyzer_reject = analyzer_sub.add_parser(
        "reject", help="Human-reject a recommendation and record a calibration label"
    )
    p_analyzer_reject.add_argument("rec_id", help="Analyzer recommendation ID")
    p_analyzer_reject.set_defaults(func=cmd_analyzer_reject)

    p_next = subparsers.add_parser(
        "next",
        help="Print pending doc feedback rows (for CC session /next integration)",
    )
    p_next.set_defaults(func=cmd_next)

    # video
    p_video = subparsers.add_parser(
        "video",
        help="Analyse a video file: scene detection + OCR + Gemini semantic validation",
    )
    p_video.add_argument("filepath", help="Path to video file (e.g. demo.mp4)")
    p_video.add_argument(
        "--prompt",
        default="Describe the UI flow and validate expected states",
        help="Analysis prompt",
    )
    p_video.add_argument(
        "--output",
        default=None,
        help="Output directory (default: ~/.local/state/aido/video-analysis/)",
    )
    p_video.add_argument(
        "--model", default="gemini-2.5-flash", help="Override LLM model (default: gemini-2.5-flash)"
    )
    p_video.add_argument(
        "--cv-only",
        action="store_true",
        default=False,
        help="Skip Tier 1 LLM; Tier 2 CV output only",
    )
    p_video.add_argument(
        "--check-only",
        action="store_true",
        default=False,
        help="Binary pass/fail only; auto-selects Flash-Lite (1,000 RPD)",
    )
    p_video.add_argument(
        "--use-paid-tier",
        action="store_true",
        default=False,
        help="Opt in to paid Gemini API; triggers AskUserQuestion + spend check",
    )
    p_video.add_argument(
        "--scene-detector",
        choices=["pyscenedetect", "transnetv2", "ffmpeg"],
        default="pyscenedetect",
        help="Scene detection engine (default: pyscenedetect)",
    )
    p_video.add_argument(
        "--ocr",
        choices=["auto", "apple-vision", "rapidocr", "easyocr", "tesseract"],
        default="auto",
        help="OCR engine (default: auto — platform dispatch)",
    )
    p_video.add_argument(
        "--ui-detection",
        action="store_true",
        default=False,
        help="Enable YOLO11n UI element detection (requires a separately installed provider)",
    )
    p_video.add_argument(
        "--threshold",
        type=float,
        default=3.0,
        help="PySceneDetect adaptive threshold (default: 3.0)",
    )
    p_video.set_defaults(func=cmd_video)

    # websearch / webfetch (TASK-0 T-04) — Foundry-backed web access from Vertex sessions
    from aido.cmd_web import cmd_webfetch, cmd_websearch

    p_websearch = subparsers.add_parser(
        "websearch",
        help="Search the web via Foundry (usable from Vertex CC sessions via Bash)",
    )
    p_websearch.add_argument("query", help="Search query")
    p_websearch.add_argument(
        "--json",
        action="store_true",
        default=False,
        help="Output JSON with response and raw search call metadata",
    )
    p_websearch.set_defaults(func=cmd_websearch)

    p_webfetch = subparsers.add_parser(
        "webfetch",
        help="Fetch a URL via httpx (usable from Vertex CC sessions via Bash)",
    )
    p_webfetch.add_argument("url", help="URL to fetch (must start with http:// or https://)")
    p_webfetch.add_argument(
        "--no-summarize",
        dest="no_summarize",
        action="store_true",
        default=False,
        help="Skip Claude summarization; return raw content",
    )
    p_webfetch.add_argument(
        "--max-chars",
        dest="max_chars",
        type=int,
        default=8000,
        help="Character limit before summarization kicks in (default: 8000)",
    )
    p_webfetch.add_argument(
        "--summarize-retries",
        dest="summarize_retries",
        type=int,
        default=2,
        help="Exponential-backoff retries for transient summarizer 403/5xx errors before raw fallback (default: 2)",
    )
    p_webfetch.set_defaults(func=cmd_webfetch)

    # config explain (TASK-0 Phase 1 / D9) — print option spec for a backend+model
    from aido.cmd_config import cmd_config_explain

    p_config = subparsers.add_parser(
        "config",
        help="Backend config inspection commands",
    )
    config_sub = p_config.add_subparsers(dest="config_command", required=True)
    p_config_explain = config_sub.add_parser(
        "explain",
        help="Print the option spec (capabilities + accepted options) for a backend+model",
    )
    p_config_explain.add_argument(
        "backend", help="Backend name: api, vertex, cc_agent, routing, disabled"
    )
    p_config_explain.add_argument("model", nargs="?", default="", help="Optional model alias or id")
    p_config_explain.set_defaults(func=cmd_config_explain)

    # validate-backends (TASK-0 OQ3) — verify MODEL_BACKEND_REGISTRY vs live backends
    from aido.cmd_validate_backends import cmd_validate_backends

    p_validate_backends = subparsers.add_parser(
        "validate-backends",
        help="Print the model→backend registry; --live probes backends and flags drift",
    )
    p_validate_backends.add_argument(
        "--live",
        action="store_true",
        default=False,
        help="Send a tiny probe call per configured registry pair and flag drift (makes API calls)",
    )
    p_validate_backends.set_defaults(func=cmd_validate_backends)

    # doctor — environment health check + optional self-repair
    from aido.cmd_doctor import cmd_doctor

    p_doctor = subparsers.add_parser(
        "doctor",
        help="Audit feature dependencies + backend config; --fix installs missing extras",
    )
    p_doctor.add_argument(
        "--fix",
        action="store_true",
        default=False,
        help="Install missing feature dependencies (opt-in; mutates the environment)",
    )
    p_doctor.set_defaults(func=cmd_doctor)

    p_validate = subparsers.add_parser(
        "validate",
        help="Validate citations in a research doc",
    )
    p_validate.add_argument("path", help="Path to the markdown document to validate")
    p_validate.add_argument(
        "--patch",
        action="store_true",
        help="Patch FAIL/NLI citations inline in the document (rewrites file in-place)",
    )
    p_validate.add_argument(
        "--output",
        metavar="PATH",
        default=None,
        help="Write patched document to this path instead of stdout",
    )
    p_validate.add_argument(
        "--no-llm",
        action="store_true",
        dest="no_llm",
        help="Disable Haiku LLM fallback for citations with no retrievable snippet",
    )
    p_validate.add_argument(
        "--model",
        default="haiku",
        choices=["haiku", "sonnet", "opus"],
        help="Model for citation resolution (default: haiku)",
    )
    p_validate.set_defaults(func=cmd_validate)

    # TASK-0 Phase 2 commands (stub create, migrate-doc/docs/all-projects, validate-doc/docs)
    from aido.cli_doc_contract import register_subparsers as _register_doc_contract_cli

    _register_doc_contract_cli(subparsers)

    from aido.cli_audit_loop import add_audit_loop_subparser
    from aido.cli_loop import add_loop_subparser

    add_loop_subparser(subparsers)
    add_audit_loop_subparser(subparsers)

    args = parser.parse_args()

    # Apply log level from --verbose / --quiet flags.
    if getattr(args, "verbose", False) or getattr(args, "quiet", False):
        from aido.logging_config import configure_logging as _configure_logging

        if args.verbose:
            _configure_logging(level=logging.DEBUG)
        elif args.quiet:
            _configure_logging(level=logging.ERROR)

    from aido.canonical_resources import canonical_resource_invocation

    try:
        # Canonical package fallback feedback is once per CLI command, while
        # ContextVar scoping prevents it leaking into another library/CLI run.
        with canonical_resource_invocation():
            rc = args.func(args)
    except (ValueError, FileNotFoundError, MissingPlatformError) as e:
        log.error("cli_error", msg=f"\n[Error] {e}")
        raise SystemExit(1) from None
    # Propagate a handler's int exit code (e.g. cmd_validate_doc returns 1 on
    # errors). Without this, commands that report failure via return value — not
    # SystemExit — always exited 0, silently passing the pre-commit doc gate.
    if isinstance(rc, int) and rc != 0:
        raise SystemExit(rc)


if __name__ == "__main__":
    main()
