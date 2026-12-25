"""Tests for structured error parser — cargo, clippy, test output."""

import json

from aido.shared.diagnostics import (
    format_errors_for_prompt,
    parse_cargo_diagnostics,
    parse_clippy_diagnostics,
    parse_test_output,
)

# Sample cargo --message-format=json output
CARGO_ERROR_JSON = json.dumps(
    {
        "reason": "compiler-message",
        "message": {
            "level": "error",
            "message": "cannot find value `foo` in this scope",
            "code": {"code": "E0425"},
            "spans": [
                {
                    "file_name": "src/main.rs",
                    "line_start": 42,
                    "column_start": 5,
                    "is_primary": True,
                }
            ],
        },
    }
)

CARGO_WARNING_JSON = json.dumps(
    {
        "reason": "compiler-message",
        "message": {
            "level": "warning",
            "message": "unused variable: `x`",
            "code": {"code": "unused_variables"},
            "spans": [
                {
                    "file_name": "src/lib.rs",
                    "line_start": 10,
                    "column_start": 9,
                    "is_primary": True,
                }
            ],
        },
    }
)

CARGO_ARTIFACT_JSON = json.dumps(
    {
        "reason": "compiler-artifact",
        "target": {"name": "mylib"},
    }
)


class TestParseCarDiagnostics:
    """Tests for cargo JSON output parsing."""

    def test_parses_error(self):
        errors = parse_cargo_diagnostics(CARGO_ERROR_JSON)
        assert len(errors) == 1
        assert errors[0]["file"] == "src/main.rs"
        assert errors[0]["line"] == 42
        assert errors[0]["severity"] == "error"
        assert "foo" in errors[0]["message"]
        assert errors[0]["code"] == "E0425"

    def test_parses_warning(self):
        errors = parse_cargo_diagnostics(CARGO_WARNING_JSON)
        assert len(errors) == 1
        assert errors[0]["severity"] == "warning"
        assert errors[0]["file"] == "src/lib.rs"

    def test_ignores_artifacts(self):
        errors = parse_cargo_diagnostics(CARGO_ARTIFACT_JSON)
        assert len(errors) == 0

    def test_handles_multiple_lines(self):
        multi = f"{CARGO_ERROR_JSON}\n{CARGO_WARNING_JSON}\n{CARGO_ARTIFACT_JSON}"
        errors = parse_cargo_diagnostics(multi)
        assert len(errors) == 2

    def test_handles_empty_input(self):
        assert parse_cargo_diagnostics("") == []

    def test_handles_invalid_json(self):
        assert parse_cargo_diagnostics("not json\nalso not json") == []

    def test_handles_no_spans(self):
        no_span = json.dumps(
            {
                "reason": "compiler-message",
                "message": {
                    "level": "error",
                    "message": "aborting due to previous error",
                    "spans": [],
                },
            }
        )
        errors = parse_cargo_diagnostics(no_span)
        assert len(errors) == 1
        assert errors[0]["file"] == ""

    def test_clippy_uses_same_parser(self):
        errors = parse_clippy_diagnostics(CARGO_ERROR_JSON)
        assert len(errors) == 1


class TestParseTestOutput:
    """Tests for cargo test output parsing."""

    def test_parses_passing_summary(self):
        output = "test result: ok. 42 passed; 0 failed; 3 ignored"
        result = parse_test_output(output)
        assert result["passed"] == 42
        assert result["failed"] == 0
        assert result["ignored"] == 3
        assert result["total"] == 45

    def test_parses_failing_summary(self):
        output = "test result: FAILED. 10 passed; 2 failed; 0 ignored"
        result = parse_test_output(output)
        assert result["passed"] == 10
        assert result["failed"] == 2

    def test_extracts_failure_names(self):
        output = (
            "test my_module::test_foo ... FAILED\n"
            "test my_module::test_bar ... FAILED\n"
            "test result: FAILED. 5 passed; 2 failed; 0 ignored"
        )
        result = parse_test_output(output)
        assert "my_module::test_foo" in result["failures"]
        assert "my_module::test_bar" in result["failures"]

    def test_handles_empty_output(self):
        result = parse_test_output("")
        assert result["total"] == 0
        assert result["failures"] == []


class TestFormatErrorsForPrompt:
    """Tests for error formatting."""

    def test_formats_errors(self):
        errors = [
            {
                "file": "src/main.rs",
                "line": 42,
                "severity": "error",
                "message": "cannot find value",
                "code": "E0425",
            },
        ]
        result = format_errors_for_prompt(errors)
        assert "src/main.rs:42" in result
        assert "cannot find value" in result
        assert "[E0425]" in result

    def test_caps_at_max_errors(self):
        errors = [
            {"file": f"file{i}.rs", "line": i, "severity": "error", "message": f"err {i}"}
            for i in range(20)
        ]
        result = format_errors_for_prompt(errors, max_errors=5)
        assert "15 more errors" in result

    def test_empty_errors(self):
        assert format_errors_for_prompt([]) == "No errors."

    def test_truncates_long_output(self):
        errors = [
            {"file": "f.rs", "line": 1, "severity": "error", "message": "x" * 500}
            for _ in range(10)
        ]
        result = format_errors_for_prompt(errors, max_chars=200)
        assert len(result) <= 220  # some slack for truncation message
