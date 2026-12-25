#!/usr/bin/env bash
# smoke-test-draft.sh — Manual E2E smoke validation for aido draft research.
#
# Usage: ./scripts/smoke-test-draft.sh
#
# Creates a tmp dir, runs aido draft research --smoke, validates output,
# prints PASS or FAIL: <reason>, then cleans up.

set -euo pipefail

TMP_DIR=""

cleanup() {
    if [[ -n "${TMP_DIR}" && -d "${TMP_DIR}" ]]; then
        rm -rf "${TMP_DIR}"
    fi
}
trap cleanup EXIT

fail() {
    echo "FAIL: $1" >&2
    exit 1
}

# --- Setup ---
TMP_DIR="$(mktemp -d)"
export AIDO_PROJECT_ROOT="${TMP_DIR}"

# Strip git vars that might be inherited from a pre-push hook
unset GIT_DIR GIT_WORK_TREE GIT_INDEX_FILE 2>/dev/null || true

echo "Running: aido draft research --smoke"
echo "Tmp dir: ${TMP_DIR}"
echo ""

# --- Run ---
OUTPUT_FILE="${TMP_DIR}/smoke-run.log"
aido draft research --smoke \
    >"${OUTPUT_FILE}" 2>&1 \
    </dev/null
EXIT_CODE=$?

# --- Validate exit code ---
if [[ "${EXIT_CODE}" -ne 0 ]]; then
    echo "--- Output ---"
    cat "${OUTPUT_FILE}"
    fail "aido draft research --smoke exited ${EXIT_CODE} (expected 0)"
fi

COMBINED_OUTPUT="$(cat "${OUTPUT_FILE}")"

# --- Validate banner ---
if ! echo "${COMBINED_OUTPUT}" | grep -q "\[SMOKE MODE\]"; then
    echo "--- Output ---"
    echo "${COMBINED_OUTPUT}"
    fail "Banner '[SMOKE MODE]' not found in output"
fi

# --- Find stub path from output ---
# structlog wraps msg in single quotes: msg='\n  [draft] Stub created: /path/to/file'
STUB_PATH="$(echo "${COMBINED_OUTPUT}" | grep '\[draft\] Stub created:' | sed "s/.*\[draft\] Stub created: //" | tr -d "' \t\r\n")"

if [[ -z "${STUB_PATH}" ]]; then
    echo "--- Output ---"
    echo "${COMBINED_OUTPUT}"
    fail "Could not find stub path in output (looked for '[draft] Stub created:')"
fi

# --- Validate stub file exists ---
if [[ ! -f "${STUB_PATH}" ]]; then
    fail "Stub file not found: ${STUB_PATH}"
fi

# --- Validate stub sections populated ---
if ! grep -q 'AIDO:BEGIN section="findings"' "${STUB_PATH}"; then
    echo "--- Stub contents ---"
    cat "${STUB_PATH}"
    fail "Stub missing findings section: ${STUB_PATH}"
fi

if ! grep -q 'AIDO:BEGIN section="sources"' "${STUB_PATH}"; then
    echo "--- Stub contents ---"
    cat "${STUB_PATH}"
    fail "Stub missing sources section: ${STUB_PATH}"
fi

# --- All checks passed ---
echo ""
echo "PASS"
echo "  Banner:   [SMOKE MODE] confirmed"
echo "  Stub:     ${STUB_PATH}"
echo "  Sections: findings + sources populated"
