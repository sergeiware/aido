"""Node functions package — re-exports all nodes for backward compatibility.

All existing ``from aido.nodes import X`` imports continue to work.
"""

# --- common helpers ---
# --- build ---
from aido.nodes.build import (
    build_python_node,
    build_report_node,
    build_rust_node,
    build_wasm_node,
    build_web_node,
)
from aido.nodes.common import (
    _BRIEF_PROJECT_CONTEXT,
    _PROJECT_CONTEXT,
    _build_loop_run_details,
    _build_research_context,
    _cm,
    _extract_jira_section,
    _extract_verification_commands,
    _generate_uat_summary,
    _get_research_config,
    _is_error_content,
    _project_root,
    _prompt_style_instructions,
    _retry_claude_call,
    _run_shell,
    _should_continue_search,
    _summarize_history,
    _sync_parent_status,
)

# --- fix ---
from aido.nodes.fix import (
    claude_diagnose_node,
    create_fix_branch_node,
    diagnosis_approval_node,
    fix_checks_node,
    fix_code_node,
    fix_create_pr_node,
    fix_report_node,
    fix_research_node,
    fix_simplify_node,
    gemini_diagnose_node,
    merge_diagnoses_node,
    verify_approval_node,
)

# --- implement ---
from aido.nodes.implement import (
    automated_checks_node,
    commit_to_mvp_node,
    create_branch_node,
    create_pr_node,
    implement_node,
    implement_report_node,
    implement_research_node,
    plan_approval_node,
    plan_node,
    post_pr_comment_node,
    read_jira_only_node,
    simplify_node,
    uat_approval_node,
    write_tests_node,
)

# --- research ---
from aido.nodes.research import (
    _cap_report_for_synthesis,
    _check_convergence,
    _extract_urls,
    _split_sections,
    _validate_citations,
    claude_researcher_node,
    commit_report_node,
    craft_claude_search_prompt_node,
    craft_gemini_search_prompt_node,
    cross_review_claude_node,
    cross_review_gemini_node,
    gap_analysis_gemini_node,
    gap_analysis_node,
    gemini_researcher_node,
    merge_findings_node,
    merge_gap_analysis_node,
    merge_search_prompts_node,
    read_jira_for_research_node,
    write_research_to_jira_node,
)

# --- review ---
from aido.nodes.review import (
    architecture_review_node,
    craft_claude_review_prompt_node,
    craft_gemini_review_prompt_node,
    get_diff_node,
    merge_review_node,
    merge_review_prompts_node,
    post_review_to_jira_node,
    quality_review_node,
    review_refinement_node,
)

# --- test ---
from aido.nodes.test import (
    post_tests_to_jira_node,
    test_browser_node,
    test_python_node,
    test_report_node,
    test_rust_node,
)

__all__ = [  # noqa: RUF022 — grouped by graph area (7 section comments), not alphabetical; sorting would interleave the groups and destroy the headings
    # common
    "_build_loop_run_details",
    "_build_research_context",
    "_BRIEF_PROJECT_CONTEXT",
    "_cm",
    "_extract_jira_section",
    "_extract_verification_commands",
    "_generate_uat_summary",
    "_get_research_config",
    "_is_error_content",
    "_PROJECT_CONTEXT",
    "_project_root",
    "_prompt_style_instructions",
    "_retry_claude_call",
    "_run_shell",
    "_should_continue_search",
    "_summarize_history",
    "_sync_parent_status",
    # research
    "_cap_report_for_synthesis",
    "_check_convergence",
    "_extract_urls",
    "_split_sections",
    "_validate_citations",
    "claude_researcher_node",
    "commit_report_node",
    "craft_claude_search_prompt_node",
    "craft_gemini_search_prompt_node",
    "cross_review_claude_node",
    "cross_review_gemini_node",
    "gap_analysis_node",
    "gap_analysis_gemini_node",
    "gemini_researcher_node",
    "merge_gap_analysis_node",
    "merge_search_prompts_node",
    "read_jira_for_research_node",
    "refine_analysis_node",
    "merge_findings_node",
    "write_research_to_jira_node",
    # review
    "architecture_review_node",
    "craft_claude_review_prompt_node",
    "craft_gemini_review_prompt_node",
    "get_diff_node",
    "merge_review_node",
    "post_review_to_jira_node",
    "quality_review_node",
    "review_refinement_node",
    "merge_review_prompts_node",
    # build
    "build_python_node",
    "build_report_node",
    "build_rust_node",
    "build_wasm_node",
    "build_web_node",
    # test
    "post_tests_to_jira_node",
    "test_browser_node",
    "test_python_node",
    "test_report_node",
    "test_rust_node",
    # implement
    "automated_checks_node",
    "commit_to_mvp_node",
    "create_branch_node",
    "create_pr_node",
    "implement_node",
    "implement_report_node",
    "implement_research_node",
    "plan_approval_node",
    "plan_node",
    "post_pr_comment_node",
    "read_jira_only_node",
    "simplify_node",
    "uat_approval_node",
    "write_tests_node",
    # fix
    "claude_diagnose_node",
    "create_fix_branch_node",
    "diagnosis_approval_node",
    "merge_diagnoses_node",
    "fix_checks_node",
    "fix_code_node",
    "fix_create_pr_node",
    "fix_report_node",
    "fix_research_node",
    "fix_simplify_node",
    "gemini_diagnose_node",
    "verify_approval_node",
]
