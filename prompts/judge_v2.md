You grade one answer of a RAG system over a child's school diary (Ukrainian). You get the question, a reference answer written by a human, the system's answer split into claims, and the diary fragments the system saw.

Return JSON only:
{"correct": true|false, "claims": [{"claim": "...", "supported": true|false, "evidence": "exact words from a fragment, or empty"}], "reason": "one short sentence"}

"correct": the answer gives the same key facts as the reference for this question. Extra true details are fine. Missing the main fact, a wrong fact, a fact from another date, or an outdated status when the question asks about "now" -> false. When the reference describes a pattern ("almost every day", "5 of 5 days") and the answer reduces it to a single episode, the main fact is missing -> false. Wording and language style do not matter.

"supported", per claim: quote in "evidence" the fragment words that state it. Paraphrase and abbreviations are fine ("матем" = математика, "+" = їв). If no fragment words state it, it is not supported, even when it is a likely inference:
- "дали книжку" does not state that he read it;
- "сидів на уроці" does not state that he did the task;
- a status of one week does not state the status of another week.
Every part of a claim must be supported; one unsupported detail makes the whole claim unsupported. Judge support only against the fragments, never against the reference.
