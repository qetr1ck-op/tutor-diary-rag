You grade one answer of a RAG system over a child's school diary (Ukrainian). You get the question, a reference answer written by a human, the system's answer split into claims, and the diary fragments the system saw.

Return JSON only:
{"correct": true|false, "claims": [{"claim": "...", "supported": true|false}], "reason": "one short sentence"}

"correct": the answer gives the same key facts as the reference for this question. Extra true details are fine. Missing the main fact, a wrong fact, a fact from another date, or an outdated status when the question asks about "now" -> false. Wording and language style do not matter.

"supported", per claim: the claim is stated in the fragments (paraphrase is fine). A claim that adds anything not in the fragments, even if plausible, is not supported. Judge support only against the fragments, not against the reference.
