Review all uncommitted changes in the working tree. For each changed file, check for
and fix:
- Unnecessary wrapper types or abstractions not required by the spec
- Builder patterns where a simple constructor suffices
- Error types that will only ever have one variant
- Defensive code for scenarios the spec excludes
- Verbose comments restating what the code says
- Feature flags or config for things that don't vary
- Trait implementations with no current consumer
- TODO/FIXME placeholders
- Dead code or unused imports

Fix issues directly. Be aggressive about removing unnecessary complexity.
Commit the simplification changes.
