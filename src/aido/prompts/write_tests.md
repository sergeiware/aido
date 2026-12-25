You are writing tests FIRST (TDD style) for the following implementation plan.

## Rules
- Write tests that compile but FAIL (the production code doesn't exist yet)
- Use `todo!()` for types/functions that don't exist yet if needed to make tests compile
- Each Given/When/Then acceptance criterion must map to at least one test
- Follow the naming convention: test_{{given}}*{{when}}*{{then}}
- Use realistic data from JSON configs in configs/ where applicable — do NOT fabricate inline data
- Assert behavior through the public API, not implementation details
- Integration tests should round-trip through serde (serialize -> deserialize -> assert)
- Commit the test files with message: "test(core): {jira_key} add failing tests"

## Implementation Plan
{plan}

## Jira Specification (full description)
{jira_description}
{ac_section}{strategy_section}
