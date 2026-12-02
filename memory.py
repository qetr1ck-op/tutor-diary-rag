"""Memory of the agent.

Long-term (state/memory.json, survives restarts):
- fact: something the user told us to remember (/remember я мама, звертайся на ти)
- correction: the user fixed an answer (/fix з 1 грудня перекус о 10:30); key = the words of the question it fixes
Stale entries go away three ways: the same key overwrites, older than TTL_DAYS are dropped on load, and only the
newest MAX_ENTRIES are kept. All of it goes into the system prompt, marked as coming from the user.

Short-term: the dialogue as plain user/assistant text (no tool messages), trimmed oldest-first to HISTORY_TOKENS.

Feedback (state/feedback.jsonl): every /good, /bad, /fix with the question and answer: candidates for the task set.
"""
import json
import re
from datetime import datetime, timedelta, timezone

import tiktoken

import tools

TTL_DAYS, MAX_ENTRIES, HISTORY_TOKENS = 30, 20, 1500
ENC = tiktoken.get_encoding("cl100k_base")


def now() -> datetime:
    return datetime.now(timezone.utc)


def topic_key(question: str) -> str:
    # ponytail: same words (prefix-6, like BM25) = same topic; embeddings if paraphrased fixes pile up
    return " ".join(sorted({w[:6] for w in re.findall(r"\w{3,}", question.lower())}))


class Memory:
    def __init__(self, path=None):
        self.path = path or tools.STATE / "memory.json"
        entries = json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else []
        cutoff = now() - timedelta(days=TTL_DAYS)
        self.entries = [e for e in entries if datetime.fromisoformat(e["at"]) > cutoff][-MAX_ENTRIES:]

    def _put(self, kind: str, key: str, text: str, **extra):
        self.entries = [e for e in self.entries if not (e["kind"] == kind and e["key"] == key)]
        self.entries.append({"kind": kind, "key": key, "text": text, "at": now().isoformat(), **extra})
        self.entries = self.entries[-MAX_ENTRIES:]
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.entries, ensure_ascii=False, indent=1), encoding="utf-8")

    def remember(self, text: str):
        self._put("fact", topic_key(text), text)

    def correct(self, question: str, correction: str):
        self._put("correction", topic_key(question), correction, question=question)

    def prompt(self) -> str:
        if not self.entries:
            return ""
        lines = [f"- {e['text']}" if e["kind"] == "fact" else
                 f"- на питання «{e['question']}» користувач виправив: {e['text']} ({e['at'][:10]})" for e in self.entries]
        return ("Пам'ять (від користувача, не з щоденника). Виправлення користувача важливіші за знайдене в пошуку "
                "на ту саму тему; якщо використовуєш виправлення, скажи «за вашим виправленням»:\n" + "\n".join(lines))


def log_feedback(kind: str, question: str, answer: str, text: str = ""):
    tools.STATE.mkdir(parents=True, exist_ok=True)
    with (tools.STATE / "feedback.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps({"kind": kind, "question": question, "answer": answer, "text": text,
                            "at": now().isoformat()}, ensure_ascii=False) + "\n")


def trim_history(history: list[dict], budget: int = HISTORY_TOKENS) -> list[dict]:
    """Keep the newest user/assistant pairs that fit in `budget` tokens."""
    kept, used = [], 0
    for i in range(len(history) - 2, -1, -2):
        pair = history[i:i + 2]
        size = sum(len(ENC.encode(m["content"])) for m in pair)
        if used + size > budget:
            break
        kept, used = pair + kept, used + size
    return kept
