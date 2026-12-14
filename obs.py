"""Observability: one JSON trace line per request (logs/trace.jsonl), Prometheus counters in Redis, request events.

Deep code (search_diary in a worker thread, the LLM failover) reports through note(): a ContextVar holds the
current request's event list, and asyncio.to_thread copies the context, so the thread appends to the same list.
Everything written to disk goes through guardrails.mask_deep first: the trace never holds raw PII.
"""
import json
import os
import time
from contextvars import ContextVar
from pathlib import Path

import guardrails

ROOT = Path(__file__).resolve().parent
TRACE_LOG = Path(os.getenv("TRACE_LOG", ROOT / "logs" / "trace.jsonl"))
BUCKETS = (0.25, 0.5, 1, 2, 5, 10, 20, 30, 60)
METRICS = "metrics"            # one Redis hash: field = the series line, value = the number
WINDOW = "win:{minute}"        # per-minute counters for the alert, 10 min TTL

events: ContextVar[list | None] = ContextVar("obs_events", default=None)


def note(kind: str, **data):
    """Record an event for the current request (no-op outside a request: CLI, evals)."""
    if (ev := events.get()) is not None:
        ev.append({"kind": kind, **data})


class Span:
    """with Span("rerank"): ... -> note("span", name, ms)."""

    def __init__(self, name: str):
        self.name = name

    def __enter__(self):
        self.t0 = time.perf_counter()

    def __exit__(self, *exc):
        note("span", name=self.name, ms=round((time.perf_counter() - self.t0) * 1000, 1))


# ---------------------------------------------------------------- "не знаю": the same markers the agent evals use

_TASKS = json.loads((ROOT / "evals" / "agent_tasks.json").read_text(encoding="utf-8"))
IDK_MARKERS = tuple({m for t in _TASKS if t["kind"] == "no_answer" for group in t.get("must", []) for m in group})


def is_idk(answer: str, citations: list) -> bool:
    return not citations and any(m in answer.lower() for m in IDK_MARKERS)


# ---------------------------------------------------------------- trace

def spans(trace: dict, ev: list, guard_in_ms: float) -> list[dict]:
    """The request as stages: guard_in, model calls, tools (search split into retrieve and rerank), guard_out."""
    out = [{"name": "guard_in", "ms": guard_in_ms}]
    for i, s in enumerate(trace.get("steps", [])):
        out.append({"name": "model", "step": i + 1, "model": s.get("model"), "ms": s.get("ms"),
                    "tokens_in": s["tokens"][0], "tokens_out": s["tokens"][1]})
        out += [{"name": f"tool:{c['name']}", "step": i + 1, "status": c["status"], "attempts": c["attempts"], "ms": c["ms"]}
                for c in trace.get("tool_calls", []) if c["step"] == i + 1]
    out += [{"name": e["name"], "ms": e["ms"]} for e in ev if e["kind"] == "span"]
    return out


def write_trace(record: dict):
    TRACE_LOG.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(guardrails.mask_deep(record), ensure_ascii=False)
    with TRACE_LOG.open("a", encoding="utf-8") as f:    # ponytail: sync append of one line, a queue if disk gets slow
        f.write(line + "\n")


# ---------------------------------------------------------------- metrics (Redis hash, rendered as Prometheus text)

def series(name: str, **labels) -> str:
    return name + ("{" + ",".join(f'{k}="{v}"' for k, v in sorted(labels.items())) + "}" if labels else "")


async def count(r, name: str, by: float = 1, **labels):
    await r.hincrbyfloat(METRICS, series(name, **labels), by)


async def observe(r, name: str, seconds: float, **labels):
    async with r.pipeline(transaction=False) as p:
        for le in (*BUCKETS, "+Inf"):
            if le == "+Inf" or seconds <= le:
                p.hincrbyfloat(METRICS, series(f"{name}_bucket", le=le, **labels), 1)
        p.hincrbyfloat(METRICS, series(f"{name}_sum", **labels), seconds)
        p.hincrbyfloat(METRICS, series(f"{name}_count", **labels), 1)
        await p.execute()


async def window(r, **fields):
    """Per-minute counters the alert reads (requests, fallback, provider_down)."""
    key = WINDOW.format(minute=int(time.time() // 60))
    async with r.pipeline(transaction=False) as p:
        for f, v in fields.items():
            p.hincrby(key, f, v)
        p.expire(key, 600)
        await p.execute()


async def render(r, owners: dict) -> str:
    """Counters from Redis + gauges computed now: budget used per key, jobs running, cache size."""
    lines = [f"{k} {float(v):g}" for k, v in sorted((await r.hgetall(METRICS)).items())]
    day = time.strftime("%Y-%m-%d", time.gmtime())
    for key, owner in owners.items():
        used = float(await r.get(f"budget:{key}:{day}") or 0)
        lines.append(f'{series("budget_used_usd", owner=owner)} {used:g}')
    running = 0
    async for k in r.scan_iter("job:*"):
        running += (await r.hget(k, "status")) in ("queued", "running")
    lines.append(f"jobs_running {running}")
    lines.append(f"cache_entries {sum([1 async for _ in r.scan_iter('cache:*')])}")
    return "\n".join(lines) + "\n"
