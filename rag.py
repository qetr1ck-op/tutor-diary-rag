"""Step 3: answer only from retrieved diary chunks, with a source on every claim; "не знаю" when there is no data.

    python rag.py "Що Макс їв на обід 9 жовтня?"
"""
import json
import os
import sys
import time

import tiktoken
from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, ConfigDict

from search import Retriever, load_chunks

ROOT = os.path.dirname(os.path.abspath(__file__))
ANSWER_MODEL = os.getenv("ANSWER_MODEL", "google/gemini-3.1-flash-lite")
PRICE_IN, PRICE_OUT = 0.25, 1.5           # $ per 1M tokens for ANSWER_MODEL (OpenRouter listing)
PROMPT_VERSION = os.getenv("PROMPT", "answer_v1")
K = int(os.getenv("K", "5"))              # chunks retrieved
CONTEXT_BUDGET = int(os.getenv("CONTEXT_BUDGET", "1500"))   # max tokens of fragments in the prompt
# Below this reranker score the best chunk is not about the question: answer "не знаю" without calling the LLM.
# Tuned on the no-answer questions of the testset (evals/): see REPORT-hw2.md.
MIN_SCORE = float(os.getenv("MIN_SCORE", "-6.0"))
IDK = "У записах щоденника цього немає."
ENC = tiktoken.get_encoding("cl100k_base")


class Claim(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str
    sources: list[str]


class Answer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    found: bool
    answer: str
    claims: list[Claim]


def build_context(hits: list[dict], budget: int = CONTEXT_BUDGET) -> tuple[str, dict[str, dict]]:
    """Best-first fragments until the token budget; a fragment that does not fit is skipped, never cut."""
    parts, labels, used = [], {}, 0
    for hit in hits:
        label = f"S{len(labels) + 1}"
        block = f"[{label}] {hit['doc_id']} · {hit['section']}\n{hit['text']}"
        size = len(ENC.encode(block))
        if used + size > budget:
            continue
        parts.append(block)
        labels[label] = hit
        used += size
    return "\n\n".join(parts), labels


class RAG:
    def __init__(self, retriever: Retriever | None = None, prompt: str = PROMPT_VERSION):
        load_dotenv(os.path.join(ROOT, ".env"))
        self.client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=os.environ["OPENROUTER_API_KEY"],
                             timeout=60, max_retries=2)
        self.retriever = Retriever(load_chunks()) if retriever is None else retriever  # False: judge-only client
        self.system = open(os.path.join(ROOT, "prompts", f"{prompt}.md"), encoding="utf-8").read()
        self.prompt = prompt

    def ask(self, question: str, flt: dict | None = None) -> dict:
        started = time.perf_counter()
        hits = self.retriever.search(question, flt, k=K)
        out = {"question": question, "model": ANSWER_MODEL, "prompt": self.prompt,
               "retrieved": [h["chunk_id"] for h in hits], "top_score": round(hits[0]["score"], 3) if hits else None}
        if not hits or hits[0]["score"] < MIN_SCORE:
            return {**out, "found": False, "answer": IDK, "claims": [], "context": [], "idk_reason": "retrieval",
                    "tokens": [0, 0], "cost": 0.0, "ms": round((time.perf_counter() - started) * 1000)}

        context, labels = build_context(hits)
        resp = self.client.chat.completions.create(
            model=ANSWER_MODEL, temperature=0,
            response_format={"type": "json_schema", "json_schema": {
                "name": "answer", "strict": True, "schema": Answer.model_json_schema()}},
            messages=[{"role": "system", "content": self.system},
                      {"role": "user", "content": f"Fragments:\n\n{context}\n\nQuestion: {question}"}])
        ans = Answer.model_validate_json(resp.choices[0].message.content)

        # A source label the model invented is dropped; a claim left with no real source is dropped too.
        claims, dropped = [], 0
        for c in ans.claims:
            sources = [labels[s.strip("[]")] for s in c.sources if s.strip("[]") in labels]
            if not sources:
                dropped += 1
                continue
            claims.append({"text": c.text, "sources": [{"chunk_id": h["chunk_id"], "doc_id": h["doc_id"],
                                                        "section": h["section"], "subject": h["subject"]}
                                                       for h in sources]})
        found = ans.found and bool(claims)
        usage = resp.usage
        return {**out, "found": found, "answer": ans.answer if found else IDK, "claims": claims,
                "dropped_claims": dropped, "idk_reason": None if found else "model",
                "context": [{"label": k, "chunk_id": h["chunk_id"], "text": h["text"]} for k, h in labels.items()],
                "tokens": [usage.prompt_tokens, usage.completion_tokens],
                "cost": round((usage.prompt_tokens * PRICE_IN + usage.completion_tokens * PRICE_OUT) / 1e6, 6),
                "ms": round((time.perf_counter() - started) * 1000)}


def show(r: dict) -> None:
    print(r["answer"])
    for c in r["claims"]:
        refs = "; ".join(f"{s['doc_id']} · {s['section']}" for s in c["sources"])
        print(f"  - {c['text']}  [{refs}]")
    print(f"\n(top score {r['top_score']}, {r['tokens'][0]}+{r['tokens'][1]} tokens, ${r['cost']:.5f}, {r['ms']} ms"
          + (f", не знаю: {r['idk_reason']}" if not r["found"] else "") + ")")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit('usage: python rag.py "питання"')
    result = RAG().ask(" ".join(sys.argv[1:]))
    show(result) if sys.stdout.isatty() else print(json.dumps(result, ensure_ascii=False, indent=1))
