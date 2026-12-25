Implement the fix based on this diagnosis. Write minimal, targeted changes.

## Diagnosis
{diagnosis}

## Bug Reflection Protocol (MUST follow this order)
Before writing the fix, complete these steps:
1. **Reflect**: Why didn't existing tests catch this bug? Document the gap.
2. **Add regression test**: Write a FAILING test that reproduces the bug.
3. **Fix**: Implement the minimal fix to make the test pass.
4. **Verify**: Run tests to confirm the fix works and nothing else broke.

## Rules
- Fix ONLY the bug — no refactoring, no cleanup, no improvements
- The regression test MUST fail before the fix and pass after
- Make atomic commits with '{jira_key}' in the message
- Prefix commit messages with 'fix:'{feedback_section}
