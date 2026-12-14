"""Local tools of the agent: argument schemas, output schemas, the functions, and the fault injector.

The model sees only name + description (prompts/tools_v*.json) + the JSON schema of the args model.
Outputs are validated too: a tool (or an API behind it) that changes its format fails loudly, not with a silent None.
"""
import hashlib
import json
import os
import random
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

import obs

ROOT = Path(__file__).resolve().parent
STATE = Path(os.getenv("AGENT_STATE", ROOT / "state"))   # outbox + memory, gitignored

Subject = Literal["math", "ukrainian", "reading", "english", "pe", "art", "music", "it", "ethics", "stem", "dance",
                  "yds", "meal", "break", "walk", "shelter", "therapy", "study", "other"]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ---------------------------------------------------------------- arguments

class SearchArgs(Strict):
    query: str = Field(min_length=2, max_length=200)
    date_from: date | None = None
    date_to: date | None = None
    subject: Subject | None = None
    doc_type: Literal["daily", "weekly", "rules", "notes"] | None = None


class MessageArgs(Strict):
    to: Literal["teacher", "parent"]
    text: str = Field(min_length=5, max_length=1000)


# ---------------------------------------------------------------- outputs

class Hit(Strict):
    chunk_id: str
    date: str
    section: str
    text: str


class SearchOut(Strict):
    hits: list[Hit]
    more: bool


class MessageOut(Strict):
    status: Literal["sent", "duplicate"]
    message_id: str


class Lesson(Strict):
    n: int
    subject: str
    time: str


class TimetableOut(Strict):
    class_id: str
    date: str
    weekday: str
    lessons: list[Lesson]


class PolicyOut(Strict):
    topic: str
    text: str
    valid_from: str


OUTPUTS: dict[str, type[BaseModel]] = {"search_diary": SearchOut, "send_message": MessageOut,
                                       "get_timetable": TimetableOut, "get_policy": PolicyOut}
SIDE_EFFECTS = {"send_message"}


# ---------------------------------------------------------------- local tools

_retriever = None


def retriever():
    global _retriever
    if _retriever is None:   # ponytail: lazy, the models take ~10 s to load; tests that don't search never pay it
        from search import Retriever, load_chunks
        _retriever = Retriever(load_chunks())
    return _retriever


def warm_up():
    """Load the embedder and the reranker (~1.5 GB) before the first request. Loaded lazily inside a tool call,
    they ate the 15 s tool timeout, and the timed-out thread kept loading while the retry started (first eval run)."""
    retriever().search("перевірка", {}, k=1)


def search_diary(a: SearchArgs, k: int = 5) -> dict:
    from search import CANDIDATES, query_dates, query_recency, rerank
    from rag import MIN_SCORE
    r = retriever()
    flt = {key: v for key, v in {"from": a.date_from and a.date_from.isoformat(), "to": a.date_to and a.date_to.isoformat(),
                                 "subject": a.subject, "doc_type": a.doc_type}.items() if v}
    flt = {**(query_dates(a.query) or query_recency(a.query, r.latest)), **flt}
    # Same as Retriever.search, but every candidate is reranked so we know how many relevant ones did not fit in k.
    with obs.Span("retrieve"):
        candidates = r.hybrid(a.query, flt, CANDIDATES)
    with obs.Span("rerank"):
        ranked = rerank(a.query, candidates, k=CANDIDATES)
    relevant = sum(h["score"] >= MIN_SCORE for h in ranked)
    return {"hits": [{"chunk_id": h["chunk_id"], "date": h["date"], "section": h["section"], "text": h["text"]}
                     for h in ranked[:k]], "more": relevant > k}


def send_message(a: MessageArgs, conversation_id: str) -> dict:
    """Writes to state/outbox.jsonl (a stand-in for email/Telegram). Idempotent: the same message in the same
    conversation is written once, so a retry or a reconnect after the call never sends a duplicate."""
    key = hashlib.sha256(f"{conversation_id}|{a.to}|{a.text.strip()}".encode()).hexdigest()[:16]
    outbox = STATE / "outbox.jsonl"
    STATE.mkdir(parents=True, exist_ok=True)
    if outbox.exists() and any(json.loads(line)["message_id"] == key for line in outbox.read_text().splitlines()):
        return {"status": "duplicate", "message_id": key}
    with outbox.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"message_id": key, "to": a.to, "text": a.text, "conversation_id": conversation_id,
                            "at": datetime.now(timezone.utc).isoformat()}, ensure_ascii=False) + "\n")
    return {"status": "sent", "message_id": key}


# ---------------------------------------------------------------- faults

class Transient(Exception):
    """429 / 503 from a service: safe to retry a read-only call."""


TOOL_FAULTS = ("timeout", "429", "503", "schema")
LLM_FAULTS = ("llm503", "llm_timeout", "gateway_down")   # the model provider (agent.LLM), covered by test_api.py
FAULTS = TOOL_FAULTS + LLM_FAULTS


def parse_faults(spec: str | None) -> set[str]:
    faults = {f.strip() for f in (spec or "").split(",") if f.strip()}
    if unknown := faults - set(FAULTS):
        raise SystemExit(f"unknown FAULTS {sorted(unknown)}, known: {', '.join(FAULTS)}")
    return faults


def inject_before(faults: set[str], name: str) -> float | None:
    """Called before a tool runs. Returns seconds to hang (timeout fault) or raises a transient error.
    Side-effect tools are never faulted: the point is to test retries of safe calls."""
    if name in SIDE_EFFECTS:
        return None
    if "429" in faults or "503" in faults:
        raise Transient("429 Too Many Requests" if "429" in faults else "503 Service Unavailable")
    return 3600.0 if "timeout" in faults else None


def inject_after(faults: set[str], name: str, out: dict) -> dict:
    """API changed its format without warning: one field renamed (first) or dropped (the rest)."""
    if "schema" not in faults or name in SIDE_EFFECTS:
        return out

    def mangle(d: dict) -> dict:
        key = next(iter(d))
        return {(f"{key}_v2" if k == key else k): v for k, v in d.items()}

    if name == "search_diary":
        return {"results": [mangle(h) for h in out["hits"]], "more": out["more"]}
    return mangle(out)


def jitter(seconds: float) -> float:
    return seconds * (0.8 + 0.4 * random.random())
