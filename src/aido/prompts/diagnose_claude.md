You are debugging a bug in this project. Your job is to DIAGNOSE the root cause.

{project_context}

## Bug Report
{bug_desc}

## Jira Details
{jira_description}

## Instructions
1. Read the relevant source files to trace the code path
2. Try to reproduce the bug if possible (run tests, build, etc.)
3. Identify the ROOT CAUSE — not just symptoms
4. Identify the exact file(s) and line(s) where the bug lives
5. Do NOT fix anything — only diagnose

Output a structured diagnosis:
- **Symptoms:** what's happening
- **Root cause:** why it's happening
- **Location:** exact file(s) and line(s)
- **Proposed fix:** what to change (be specific){feedback_section}
