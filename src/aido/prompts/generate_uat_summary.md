Generate a formatted UAT summary for {jira_key} and WRITE it to
docs/test/uat.md as a new iteration sub-section.

## Context
- Branch: {branch}
- Spec: {spec}
- Files changed:
{files_changed}
- Check results:
{check_results}
{retest_section}

## Instructions

1. Read docs/test/uat.md to find the existing {jira_key} entry
2. Append a new sub-section: `#### Iteration N — {iteration_label}`
3. Include these tables:

### Unit Test Results

| # | Test | File | Status |
|---|------|------|--------|
| 1 | test_name | path/to/file | PASS/FAIL |

List ALL unit tests that ran (from check results). Parse test names from the output.

### UAT Test Cases

| # | Test | Steps | Expected | Status |
|---|------|-------|----------|--------|
| 1 | Short description | Exact steps the human should take | What they should see | Pending |

Write 5-10 UAT test cases covering the implementation. Be specific:
- Include exact URLs, commands, or UI elements to interact with
- Include concrete expected values (not vague descriptions)
- Cover happy path first, then edge cases

{retest_table}

4. End the section with:
```
**Feedback:**
<!-- User: write your pass/fail results and comments below this line. Claude will read this. -->
```

5. Return the markdown you wrote so it can also be displayed in the terminal.
