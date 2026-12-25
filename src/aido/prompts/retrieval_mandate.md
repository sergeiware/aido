## Retrieval is mandatory (grounding contract)

You MUST issue at least {min_retrieval_calls} web_search or web_fetch call(s) addressing the open gaps before you emit <RESEARCH_COMPLETE>. Ground every load-bearing claim in a retrieved source. Search whenever a claim lacks a citable source or a gap remains open. Do NOT re-fetch material that is already well covered and well sourced — calibrate retrieval to citation need, not raw volume. A stop_reason of "satisfied" is INVALID if you performed zero retrieval.
