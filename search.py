"""Step 2: embeddings in Qdrant + BM25, hybrid (RRF), reranking, metadata filters, retrieval eval.

    python search.py                                         # recall@5 / MRR per config on evals/retrieval.json
    python search.py "труднощі з математикою" --from 2026-11-01 --subject math
"""
import argparse
import hashlib
import json
import os
import re
import sys
import time
from datetime import date, timedelta
from pathlib import Path

from fastembed import TextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder
from qdrant_client import QdrantClient, models
from rank_bm25 import BM25Okapi

from ingest import MONTHS_GEN

ROOT = Path(__file__).resolve().parent
CHUNKS = ROOT / "data" / "chunks.jsonl"
QUESTIONS = ROOT / "evals" / "retrieval.json"
CACHE = ROOT / ".cache"
# Qwen/Qwen3-Embedding-0.6B was tried and dropped: 30+ min on CPU for 462 chunks, unusable in CI.
EMBED_MODELS = {"minilm": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",   # cuts input at 128 tokens
                "mpnet": "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"}    # 512 tokens
RERANKERS = {"ms-marco": "Xenova/ms-marco-MiniLM-L-6-v2", "bge-m3": "BAAI/bge-reranker-v2-m3-int8"}
EMBED = os.getenv("EMBED", "mpnet")
RERANK = os.getenv("RERANK", "bge-m3")
K, RRF_K = 5, 60
CANDIDATES = int(os.getenv("CANDIDATES", "20"))   # hybrid hits that go to the reranker: its cost grows linearly with it
_rerankers: dict[str, TextCrossEncoder] = {}


def load_chunks() -> list[dict]:
    return [json.loads(line) for line in CHUNKS.read_text(encoding="utf-8").splitlines()]


def tokenize(text: str) -> list[str]:
    # ponytail: prefix-6 "stemming" so математика/математики/математику meet in BM25; a real UA stemmer if recall needs it
    return [w[:6] for w in re.findall(r"\w+", text.lower())]


class Embedder:
    """One fastembed model + a vector cache keyed by sha256(text), so a re-run embeds only new chunks."""

    def __init__(self, key: str):
        self.name, self.model = EMBED_MODELS[key], None
        self.path = CACHE / f"embeddings_{key}.json"
        self.cache = json.loads(self.path.read_text()) if self.path.exists() else {}

    def _model(self) -> TextEmbedding:
        self.model = self.model or TextEmbedding(self.name, cache_dir=str(CACHE / "models"))
        return self.model

    def passages(self, texts: list[str]) -> list[list[float]]:
        keys = [hashlib.sha256(t.encode()).hexdigest() for t in texts]
        missing = [(k, t) for k, t in zip(keys, texts) if k not in self.cache]
        if missing:
            started = time.perf_counter()
            vectors = self._model().passage_embed([t for _, t in missing], batch_size=32)
            for i, ((k, _), v) in enumerate(zip(missing, vectors), 1):
                self.cache[k] = [round(float(x), 6) for x in v]
                if i % 100 == 0 or i == len(missing):
                    print(f"  embedded {i}/{len(missing)} with {self.name} ({time.perf_counter() - started:.0f}s)",
                          file=sys.stderr, flush=True)
            CACHE.mkdir(exist_ok=True)
            self.path.write_text(json.dumps(self.cache))
        return [self.cache[k] for k in keys]

    def query(self, text: str) -> list[float]:
        return next(iter(self._model().query_embed([text]))).tolist()


def day_num(d: str) -> int:
    return int(d.replace("-", "")) if d else 0


def query_dates(query: str) -> dict:
    """A day named in the question ("9 жовтня", "09.10", "12/11") becomes a date filter.
    Embeddings and BM25 match dates badly; a filter makes them exact."""
    m = re.search(r"\b(\d{1,2})\s+(" + "|".join(MONTHS_GEN) + r")", query.lower())
    day, month = (int(m[1]), MONTHS_GEN.index(m[2]) + 1) if m else (None, None)
    if not m and (m := re.search(r"\b(\d{1,2})[./](\d{1,2})\b", query)):
        day, month = int(m[1]), int(m[2])
    if not day or not 1 <= month <= 12:
        return {}
    iso = f"{2026 if month >= 9 else 2027}-{month:02d}-{day:02d}"  # ponytail: school year 2026/27, as in ingest
    return {"from": iso, "to": iso}


RECENT = re.compile(r"\b(зараз|тепер|нині|останн\w*|наразі)\b", re.IGNORECASE)
RECENT_DAYS = 10


def query_recency(query: str, latest: str) -> dict:
    """"Як зараз...", "останнім часом": only the last RECENT_DAYS of the diary, so an older weekly status
    (an outdated version) cannot answer a question about now."""
    if not RECENT.search(query):
        return {}
    return {"from": (date.fromisoformat(latest) - timedelta(days=RECENT_DAYS)).isoformat()}


def matches(chunk: dict, flt: dict) -> bool:
    """Metadata filter: {"from": "YYYY-MM-DD", "to": ..., "doc_type": "daily|weekly", "subject": "math"}."""
    n = day_num(chunk["date"])
    return ((not flt.get("from") or n >= day_num(flt["from"])) and (not flt.get("to") or n <= day_num(flt["to"]))
            and flt.get("doc_type", chunk["doc_type"]) == chunk["doc_type"]
            and flt.get("subject", chunk["subject"]) == chunk["subject"])


def qdrant_filter(flt: dict) -> models.Filter | None:
    must = []
    if flt.get("from") or flt.get("to"):
        must.append(models.FieldCondition(key="day_num", range=models.Range(
            gte=day_num(flt["from"]) if flt.get("from") else None, lte=day_num(flt["to"]) if flt.get("to") else None)))
    for key in ("doc_type", "subject"):
        if flt.get(key):
            must.append(models.FieldCondition(key=key, match=models.MatchValue(value=flt[key])))
    return models.Filter(must=must) if must else None


class Retriever:
    def __init__(self, chunks: list[dict], embed: str = EMBED):
        self.chunks, self.embedder = chunks, Embedder(embed)
        vectors = self.embedder.passages([c["text"] for c in chunks])
        self.qdrant = QdrantClient(":memory:")
        self.qdrant.create_collection("diary", vectors_config=models.VectorParams(
            size=len(vectors[0]), distance=models.Distance.COSINE))
        self.qdrant.upsert("diary", points=[models.PointStruct(id=i, vector=v, payload={**c, "day_num": day_num(c["date"])})
                                            for i, (c, v) in enumerate(zip(chunks, vectors))])
        self.bm25 = BM25Okapi([tokenize(c["text"]) for c in chunks])
        self.latest = max(c["date"] for c in chunks if c["date"])

    def vector(self, query: str, flt: dict, k: int = K) -> list[dict]:
        points = self.qdrant.query_points("diary", query=self.embedder.query(query), limit=k,
                                          query_filter=qdrant_filter(flt)).points
        return [{**p.payload, "score": p.score} for p in points]

    def lexical(self, query: str, flt: dict, k: int = K) -> list[dict]:
        scores = self.bm25.get_scores(tokenize(query))
        ranked = sorted((i for i, s in enumerate(scores) if s > 0 and matches(self.chunks[i], flt)),
                        key=lambda i: -scores[i])
        return [{**self.chunks[i], "score": float(scores[i])} for i in ranked[:k]]

    def hybrid(self, query: str, flt: dict, k: int = K) -> list[dict]:
        return rrf([self.vector(query, flt, CANDIDATES), self.lexical(query, flt, CANDIDATES)], k)

    def search(self, query: str, flt: dict | None = None, k: int = K, reranker: str = RERANK,
               auto_dates: bool = True) -> list[dict]:
        """The production config: date or recency filter from the question, hybrid candidates, cross-encoder rerank."""
        auto = (query_dates(query) or query_recency(query, self.latest)) if auto_dates else {}
        flt = {**auto, **(flt or {})}
        return rerank(query, self.hybrid(query, flt, CANDIDATES), k, reranker)


def rrf(rankings: list[list[dict]], k: int = K) -> list[dict]:
    """Reciprocal Rank Fusion: vector and BM25 scores live on different scales, so we fuse ranks."""
    fused: dict[str, dict] = {}
    for ranking in rankings:
        for rank, hit in enumerate(ranking, 1):
            entry = fused.setdefault(hit["chunk_id"], {**hit, "score": 0.0})
            entry["score"] += 1 / (RRF_K + rank)
    return sorted(fused.values(), key=lambda h: -h["score"])[:k]


def rerank(query: str, candidates: list[dict], k: int = K, reranker: str = RERANK) -> list[dict]:
    if not candidates:
        return []
    if reranker not in _rerankers:
        # HW4: 4 ONNX threads. The default (all cores) oversubscribes the CPU: in docker a 20-pair rerank took 3.9 s
        # with 11 threads and 3.0 s with 4, same scores to the last digit. RERANK_THREADS=0 = the old default.
        threads = int(os.getenv("RERANK_THREADS", "4")) or None
        _rerankers[reranker] = TextCrossEncoder(RERANKERS[reranker], cache_dir=str(CACHE / "models"), threads=threads)
    # Pairs sorted by length, in small batches: a batch is padded to its longest pair, so one long chunk in a single
    # batch of 20 made every pair pay for its length. RERANK_BATCH=64 = the old single batch.
    order = sorted(range(len(candidates)), key=lambda i: len(candidates[i]["text"]))
    batch = int(os.getenv("RERANK_BATCH", "64"))  # HW4: 4 was rejected, it broke agent task a24 and gave nothing in docker
    scores = [0.0] * len(candidates)
    for i, s in zip(order, _rerankers[reranker].rerank(query, [candidates[i]["text"] for i in order], batch_size=batch)):
        scores[i] = s
    return [{**c, "score": float(s)} for s, c in sorted(zip(scores, candidates), key=lambda x: -x[0])][:k]


def is_relevant(hit: dict, rel: str) -> bool:
    """rel = "daily/2026-11-12::math" (doc + subject) or "weekly/2026-W38::Загалом" (doc + section)."""
    doc_id, _, part = rel.partition("::")
    return hit["doc_id"] == doc_id and (not part or part in (hit["subject"], hit["section"]))


def evaluate(search, questions: list[dict], k: int = K) -> dict:
    hits, rr, misses, start = 0, 0.0, [], time.perf_counter()
    for q in questions:
        results = search(q["question"], q.get("filter", {}))[:k]
        rank = next((i for i, h in enumerate(results, 1) if any(is_relevant(h, r) for r in q["relevant"])), None)
        hits += rank is not None
        rr += 1 / rank if rank else 0
        if not rank:
            misses.append(q["id"])
    n = max(1, len(questions))
    return {"recall": round(hits / n, 3), "mrr": round(rr / n, 3), "misses": misses,
            "ms": round((time.perf_counter() - start) * 1000 / n)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("query", nargs="?")
    ap.add_argument("--from", dest="date_from")
    ap.add_argument("--to", dest="date_to")
    ap.add_argument("--doc-type", choices=["daily", "weekly"])
    ap.add_argument("--subject")
    ap.add_argument("--gate", action="store_true", help="exit 1 below retrieval_* in evals/thresholds.json")
    args = ap.parse_args()
    chunks = load_chunks()
    flt = {k: v for k, v in {"from": args.date_from, "to": args.date_to, "doc_type": args.doc_type,
                             "subject": args.subject}.items() if v}
    if args.query:
        for h in Retriever(chunks).search(args.query, flt):
            print(f"{h['score']:8.3f}  {h['chunk_id']:<26} {h['text'][:110]!r}")
        return

    questions = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    base, main = Retriever(chunks, "minilm"), Retriever(chunks, "mpnet")
    configs = {
        "vector minilm": lambda q, f: base.vector(q, f),
        "vector mpnet": lambda q, f: main.vector(q, f),
        "bm25": lambda q, f: main.lexical(q, f),
        "hybrid mpnet": lambda q, f: main.hybrid(q, f),
        "hybrid+ms-marco": lambda q, f: main.search(q, f, reranker="ms-marco", auto_dates=False),
        "hybrid+bge-m3": lambda q, f: main.search(q, f, reranker="bge-m3", auto_dates=False),
        "+date filter": lambda q, f: main.search(q, f, reranker="bge-m3"),
    }
    print(f"chunks {len(chunks)} | questions {len(questions)}\n\n{'config':<18}{'recall@5':>9}{'MRR':>7}{'ms/q':>7}   misses")
    results = {}
    for name, search in configs.items():
        r = results[name] = evaluate(search, questions)
        print(f"{name:<18}{r['recall']:>9.2f}{r['mrr']:>7.2f}{r['ms']:>7}   {' '.join(r['misses']) or '-'}")
    (ROOT / "evals" / "retrieval_results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    if args.gate:
        limits = json.loads((ROOT / "evals" / "thresholds.json").read_text())
        prod = results["+date filter"]
        fails = [f"{m} = {prod[m]} (min {limits[f'retrieval_{m}']})" for m in ("recall", "mrr")
                 if prod[m] < limits[f"retrieval_{m}"]]
        if fails:
            sys.exit("RETRIEVAL GATE FAILED: " + "; ".join(fails))


if __name__ == "__main__":
    main()
