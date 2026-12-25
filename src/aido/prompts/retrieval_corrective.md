## STOP — you exited without performing any retrieval

Your previous attempt ended without issuing a single web_search or web_fetch call. That is not acceptable for this gap-closure pass. You MUST now issue at least {min_retrieval_calls} web_search call(s) targeting the open gaps, fetch the most relevant results, and ground your claims in the retrieved sources before you emit <RESEARCH_COMPLETE>. Do not claim to be satisfied until you have actually retrieved sources.
