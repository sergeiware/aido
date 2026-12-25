"""Tests for store_backend.best_effort degradation policy (TASK-0 B-4).

The contract: a purely-observability store op must never be able to kill a run when the
substrate is unavailable, but a genuine SQL/programming error must still fail loudly.
"""

from __future__ import annotations

import pytest
from sqlalchemy.exc import DBAPIError, InterfaceError, OperationalError, ProgrammingError

from aido.db_engine import SubstrateDSNMissing
from aido.store_backend import StoreUnavailable, best_effort


def _raiser(exc: BaseException):
    def _fn():
        raise exc

    return _fn


class TestBestEffortDegradesOnSubstrateUnavailable:
    def test_missing_dsn_degrades_instead_of_propagating(self):
        """A machine with no substrate DSN must still complete the command.

        SubstrateDSNMissing is raised before any connection attempt, so it used to escape
        the wrapper and take down `aido research` from an observability write.
        """
        assert (
            best_effort(
                _raiser(SubstrateDSNMissing("No substrate DSN resolvable")),
                what="run_status.register",
            )
            is None
        )

    def test_missing_dsn_is_logged_as_degraded(self, caplog):
        with caplog.at_level("WARNING", logger="aido.store"):
            best_effort(_raiser(SubstrateDSNMissing("nope")), what="run_status.register")
        assert "run_status.register" in caplog.text
        assert "SubstrateDSNMissing" in caplog.text

    def test_missing_dsn_on_a_status_display_read_returns_marked_empty(self):
        """`aido status` must be able to tell "unreachable" from "no active runs"."""
        result = best_effort(_raiser(SubstrateDSNMissing("nope")), what="run_status.read_running")
        assert isinstance(result, StoreUnavailable)
        assert result == []
        assert bool(result) is True

    def test_operational_error_still_degrades(self):
        assert (
            best_effort(
                _raiser(OperationalError("stmt", {}, Exception("unreachable"))),
                what="run_status.register",
            )
            is None
        )

    def test_interface_error_still_degrades(self):
        assert (
            best_effort(
                _raiser(InterfaceError("stmt", {}, Exception("gone"))),
                what="run_status.register",
            )
            is None
        )

    def test_invalidated_dbapi_error_still_degrades(self):
        exc = DBAPIError("stmt", {}, Exception("boom"))
        exc.connection_invalidated = True
        assert best_effort(_raiser(exc), what="run_status.register") is None


class TestBestEffortStillFailsLoudly:
    def test_programming_error_propagates(self):
        """A broken query must surface in tests, not hide behind the degradation."""
        with pytest.raises(ProgrammingError):
            best_effort(
                _raiser(ProgrammingError("bad sql", {}, Exception("syntax"))),
                what="run_status.register",
            )

    def test_non_invalidated_dbapi_error_propagates(self):
        exc = DBAPIError("stmt", {}, Exception("boom"))
        exc.connection_invalidated = False
        with pytest.raises(DBAPIError):
            best_effort(_raiser(exc), what="run_status.register")

    def test_unrelated_runtime_error_propagates(self):
        """Only SubstrateDSNMissing is special-cased, not RuntimeError broadly.

        Widening to RuntimeError would swallow real bugs — SubstrateDSNMissing happens to
        subclass it, which is exactly why this needs pinning.
        """
        with pytest.raises(RuntimeError, match="a real bug"):
            best_effort(_raiser(RuntimeError("a real bug")), what="run_status.register")

    def test_value_error_propagates(self):
        with pytest.raises(ValueError):
            best_effort(_raiser(ValueError("bad value")), what="run_status.register")


class TestBestEffortPassesThroughSuccess:
    def test_returns_the_callables_value(self):
        assert best_effort(lambda: {"rows": 1}, what="run_status.register") == {"rows": 1}
