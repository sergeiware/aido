Synthesize these bug diagnoses into a single, actionable diagnosis.
Resolve contradictions, identify the most likely root cause, and propose
a concrete fix.

## Diagnosis 1 (Claude — code tracing)
{claude_diag}

## Diagnosis 2 (Gemini — pattern search)
{gemini_diag}{research_section}

Output a unified diagnosis with:
- **Root cause:** the definitive explanation
- **Location:** exact file(s) and line(s)
- **Fix plan:** step-by-step what to change
- **Risk:** what could go wrong with this fix
- **Test plan:** how to verify the fix works
