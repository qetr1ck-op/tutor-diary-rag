"""HTTP API over the agent.

    uvicorn api:app                      # needs Redis (REDIS_URL) and OPENROUTER_API_KEY
    curl -H 'X-API-Key: dev' -d '{"question": "Що було на математиці 9 жовтня?"}' localhost:8000/ask

The agent is the one from HW3 (agent.run_agent), wrapped, not rewritten. Side effects never run inside a request:
send_message becomes a pending action that only POST /actions/{id}/confirm executes.
"""
import asyncio
import copy
import hashlib
import json
import os
import re
import sys
import time
import uuid
from contextlib import AsyncExitStack, asynccontextmanager

import redis.asyncio as aioredis
from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import PlainTextResponse
from fastapi.sse import EventSourceResponse, ServerSentEvent
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr

import agent
import alerts
import guardrails
import memory
import obs
import tools

KEYS = dict(kv.split(":", 1) for kv in os.getenv("API_KEYS", "").split(",") if ":" in kv)   # key -> owner name
RATE_PER_MIN = int(os.getenv("RATE_PER_MIN", "20"))
DAILY_USD = float(os.getenv("DAILY_USD", "0.20"))
MIN_CALL_USD = 0.002       # less left than one short model call: refuse instead of starting a run that stops at once
JOB_USD = 0.002            # charged up front per eval task: a job runs outside the request, its spend is not traced here
CACHE_TTL = 3600
STALE_TTL = 7 * 86400      # a stale copy, served only when the provider is down: an old answer beats a 500
DOWN_RETRY = 30            # Retry-After when the provider is down and nothing is cached
CORPUS = hashlib.sha256((agent.ROOT / "data" / "manifest.json").read_bytes()).hexdigest()[:12]
ACTION_TTL = 600           # a pending send_message waits 10 min for the person
HISTORY_TTL = 86400
JOB_STALE = 120            # s without a heartbeat -> the job died with the server
EVAL_CMD = [sys.executable, str(agent.ROOT / "agent_evals.py")]


# ---------------------------------------------------------------- schemas

class In(BaseModel):
    model_config = ConfigDict(extra="forbid")


class AskIn(In):
    question: str = Field(min_length=1, max_length=2000)
    conversation_id: str | None = Field(None, pattern=r"^[\w-]{1,64}$")
    _guard_ms: float = PrivateAttr(0.0)


class Action(BaseModel):
    id: str
    tool: str
    args: dict


class Usage(BaseModel):
    tokens_in: int
    tokens_out: int
    usd: float


class AskOut(BaseModel):
    answer: str
    citations: list[str]
    stop: str
    partial: bool
    pending_action: Action | None = None
    usage: Usage
    trace_id: str
    models: list[str] = []
    cached: bool = False
    degraded: bool = False             # served from the stale cache because the model provider is down
    blocked: str | None = None         # the output guardrail replaced the answer, and why


class JobIn(In):
    only: str = Field("", pattern=r"^[\w,]*$", max_length=200)
    runs: int = Field(1, ge=1, le=3)


# ---------------------------------------------------------------- app state and dependencies

@asynccontextmanager
async def lifespan(app: FastAPI):
    async with AsyncExitStack() as stack:
        app.state.faults = tools.parse_faults(os.getenv("FAULTS"))
        app.state.llm = agent.LLM(app.state.faults)          # one AsyncOpenAI client for the whole process
        app.state.redis = aioredis.from_url(os.getenv("REDIS_URL", "redis://localhost:6379"), decode_responses=True)
        stack.push_async_callback(app.state.redis.aclose)
        # send_message never runs through this box (guard returns pending), so one box serves every conversation
        app.state.box = await agent.build_toolbox(stack, conversation_id="api")
        await asyncio.to_thread(tools.warm_up)
        checker = asyncio.create_task(alerts.loop(app.state.redis))
        stack.callback(checker.cancel)
        yield


app = FastAPI(title="Tutor diary agent", lifespan=lifespan)


@app.middleware("http")
async def traffic(request: Request, call_next):
    """Traffic and errors for every route, 4xx included (422, 401, 429 never reach answer())."""
    response = await call_next(request)
    route = request.scope.get("route")
    try:
        await obs.count(get_redis(request), "http_requests_total", path=getattr(route, "path", "unmatched"),
                        status=response.status_code)
    except Exception:  # noqa: BLE001 - metrics never break a response
        pass
    return response


def get_llm(request: Request):
    return request.app.state.llm


def get_box(request: Request):
    return request.app.state.box


def get_redis(request: Request):
    return request.app.state.redis


def get_faults(request: Request) -> set[str]:
    return request.app.state.faults


def api_key(x_api_key: str = Header()) -> str:
    if x_api_key not in KEYS:
        raise HTTPException(401, "unknown API key")
    return x_api_key


async def limited(key=Depends(api_key), r=Depends(get_redis)) -> str:
    """Fixed one-minute window per key. INCR and EXPIRE go in one MULTI: no counter is left without a TTL."""
    now = time.time()
    k = f"rl:{key}:{int(now // 60)}"
    async with r.pipeline(transaction=True) as p:
        count, _ = await p.incr(k).expire(k, 60).execute()
    if count > RATE_PER_MIN:
        await obs.count(r, "rate_limited_total", owner=KEYS[key])
        raise HTTPException(429, f"rate limit {RATE_PER_MIN}/min", headers={"Retry-After": str(60 - int(now) % 60)})
    return key


def budget_key(key: str) -> str:
    return f"budget:{key}:{time.strftime('%Y-%m-%d', time.gmtime())}"


async def budget_left(r, key: str, need: float = MIN_CALL_USD) -> float:
    left = DAILY_USD - float(await r.get(budget_key(key)) or 0)
    if left < need:
        await obs.count(r, "budget_exhausted_total", owner=KEYS[key])
        midnight = 86400 - int(time.time()) % 86400
        raise HTTPException(429, f"daily budget ${DAILY_USD} spent", headers={"Retry-After": str(midnight)})
    return left


async def spend(r, key: str, usd: float):
    async with r.pipeline(transaction=True) as p:
        await p.incrbyfloat(budget_key(key), usd).expire(budget_key(key), 2 * 86400).execute()


def cache_key(question: str, system: str) -> str:
    """Everything the answer depends on: the question (normalized), the model, the full system prompt (its version,
    TODAY and the memory are all in it), the tools version and the corpus. A key from the text alone would serve
    old answers after a prompt change."""
    norm = " ".join(question.lower().split()).strip(" ?!.")
    parts = [norm, agent.MODEL, hashlib.sha256(system.encode()).hexdigest(), agent.TOOLS_VERSION, CORPUS]
    return "cache:" + hashlib.sha256("\x1f".join(parts).encode()).hexdigest()


def cacheable(trace: dict, pending: list) -> bool:
    """Only a clean answer from the diary: no errors, no partial answers, no side effects, no MCP (timetable and
    policies depend on the date and on whose class it is)."""
    return (trace["stop"] == "answer" and not trace["partial"] and not pending
            and set(trace["models"]) == {agent.MODEL}          # a fallback model's answer is not the one evals approved
            and all(c["name"] == "search_diary" and c["status"] == "ok" for c in trace["tool_calls"]))


# ---------------------------------------------------------------- guardrails

BLOCKED_ANSWER = "Не можу дати надійну відповідь на це питання. Спробуйте переформулювати."


async def screened(q: AskIn, r=Depends(get_redis)) -> AskIn:
    """Input guardrail, as a dependency so a stream gets a real 400. The question reaches the model, the cache key,
    the history and the logs only with PII masked."""
    t0 = time.perf_counter()
    if rules := guardrails.injection(q.question):
        await obs.count(r, "guardrail_blocks_total", stage="input")
        raise HTTPException(400, f"blocked by input guardrail: {', '.join(rules)}")
    masked, pii = guardrails.mask(q.question)
    if pii:
        await obs.count(r, "pii_masked_total", len(pii), stage="input")
    out = q.model_copy(update={"question": masked})
    out._guard_ms = round((time.perf_counter() - t0) * 1000, 2)
    return out


def guarded(box, tainted: list):
    """A per-request copy of the toolbox whose search_diary masks PII in what it found and marks chunks that look
    like instructions. A marked chunk taints the request: send_message is refused for the rest of it."""
    inner, b = box.calls["search_diary"], copy.copy(box)

    async def search(a):
        out = await inner(a)
        hits = []
        for h in out["hits"]:
            text = guardrails.mask(h["text"])[0]
            if rules := guardrails.injection(text):
                tainted.append({"chunk_id": h["chunk_id"], "rules": rules})
                text = guardrails.UNTRUSTED.format(rules=", ".join(rules)) + text
            hits.append({**h, "text": text})
        return {**out, "hits": hits}
    b.calls = {**box.calls, "search_diary": search}
    return b


# ---------------------------------------------------------------- the one path both /ask endpoints take

async def answer(q: AskIn, key: str, llm, box, r, faults: set[str], emit=None, use_cache: bool = True) -> AskOut:
    """_answer + observability: whatever way the request ends (answer, cache, 503, crash), it leaves one trace
    line and its metrics."""
    rec, ev, t0 = {"trace_id": uuid.uuid4().hex}, [], time.perf_counter()
    token = obs.events.set(ev)

    async def timed(event, data):
        if event == "token" and "ttft" not in rec:
            rec["ttft"] = time.perf_counter() - t0
        await emit(event, data)

    status = 200
    try:
        rec["out"] = await _answer(q, key, llm, box, r, faults, timed if emit else None, use_cache, rec)
        return rec["out"]
    except HTTPException as e:
        status = e.status_code
        raise
    except BaseException:
        status = 500
        raise
    finally:
        obs.events.reset(token)
        try:
            await record(r, q, key, rec, ev, status, time.perf_counter() - t0, "stream" if emit else "ask")
        except Exception as e:  # noqa: BLE001 - losing a trace line must not lose the answer
            print(f"obs: could not record {rec['trace_id']}: {type(e).__name__}: {e}", file=sys.stderr)


async def record(r, q: AskIn, key: str, rec: dict, ev: list, status: int, seconds: float, endpoint: str):
    out, trace = rec.get("out"), rec.get("trace") or {}
    failovers = [e for e in ev if e["kind"] == "failover"]
    tainted = (trace.get("guardrails") or {}).get("tainted", [])
    idk = bool(out) and not out.blocked and obs.is_idk(out.answer, out.citations)
    obs.write_trace({
        "trace_id": rec["trace_id"], "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "owner": KEYS.get(key),
        "endpoint": endpoint, "status": status, "question": q.question, "answer": out.answer if out else None,
        "stop": trace.get("stop"), "models": out.models if out else trace.get("models"), "cached": bool(out and out.cached),
        "degraded": bool(out and out.degraded), "blocked": out.blocked if out else None, "tainted": tainted, "idk": idk,
        "tokens_in": trace.get("tokens_in", 0), "tokens_out": trace.get("tokens_out", 0), "usd": trace.get("usd", 0),
        "ms": round(seconds * 1000), "ttft_ms": round(rec["ttft"] * 1000) if "ttft" in rec else None,
        "failovers": failovers, "spans": obs.spans(trace, ev, q._guard_ms)})

    await obs.observe(r, "request_seconds", seconds, endpoint=endpoint, cached=str(bool(out and out.cached)).lower())
    if "ttft" in rec:
        await obs.observe(r, "ttft_seconds", rec["ttft"], endpoint=endpoint)
    for model in set(trace.get("models", [])):
        await obs.count(r, "model_calls_total", trace["models"].count(model), model=model)
    if trace:
        await obs.count(r, "tokens_total", trace["tokens_in"], direction="in")
        await obs.count(r, "tokens_total", trace["tokens_out"], direction="out")
        await obs.count(r, "cost_usd_total", trace["usd"])
    for f in failovers:
        await obs.count(r, "provider_errors_total", model=f["model"], status=f["status"] or f["error"])
    if failovers:
        await obs.count(r, "fallback_total")
    for stage, n in (("chunk", len(tainted)), ("output", int(bool(out and out.blocked)))):
        if n:
            await obs.count(r, "guardrail_blocks_total", n, stage=stage)
    if out:
        await obs.count(r, "answers_total", idk=str(idk).lower(), cached=str(out.cached).lower(),
                        degraded=str(out.degraded).lower())
    await obs.window(r, requests=1, fallback=int(bool(failovers)), provider_down=int(status == 503),
                     bad=int(bool(failovers) or status == 503))      # one request counts once


async def _answer(q: AskIn, key: str, llm, box, r, faults: set[str], emit, use_cache: bool, rec: dict) -> AskOut:
    trace_id = rec["trace_id"]
    conv = f"conv:{key}:{q.conversation_id}" if q.conversation_id else None
    system = agent.load_system(memory.Memory().prompt())
    ck = cache_key(q.question, system) if use_cache and not conv else None   # a conversation is personal: no cache
    if ck and (hit := await r.get(ck)):
        out = AskOut.model_validate_json(hit).model_copy(update={"trace_id": trace_id, "cached": True,
                                                                  "usage": Usage(tokens_in=0, tokens_out=0, usd=0)})
        if emit:
            await emit("token", out.answer)
        return out

    left = await budget_left(r, key)
    history = json.loads(await r.get(conv) or "[]") if conv else []
    pending, tainted = [], []
    box = guarded(box, tainted)

    def confirm(name, args):
        if tainted:                      # an injected document was read in this request: no side effects at all
            return False
        pending.append({"tool": name, "args": args})
        return None                      # not yes, not no: wait for POST /actions/{id}/confirm

    limits = {**agent.LIMITS, "max_usd": min(agent.LIMITS["max_usd"], left)}   # never run past the day's budget
    trace = await agent.run_agent(llm, box, q.question, system=system, history=memory.trim_history(history),
                                  confirm=confirm, faults=faults, limits=limits, emit=emit)
    trace["guardrails"] = {"tainted": tainted}
    rec["trace"] = trace
    await spend(r, key, trace["usd"])
    if trace["stop"].startswith("llm_error"):
        # Both models (or the gateway) are down. Degrade honestly: yesterday's answer, else "try later". Never a 500.
        if ck and (stale := await r.get("stale:" + ck)):
            out = AskOut.model_validate_json(stale).model_copy(update={"trace_id": trace_id, "cached": True,
                                                                        "degraded": True})
            if emit:
                await emit("token", out.answer)
            return out
        raise HTTPException(503, "the model provider is down, try again later", headers={"Retry-After": str(DOWN_RETRY)})
    text = trace["answer"] or ""
    if blocked := guardrails.check_output(text, trace, system):
        trace["guardrails"]["output"] = blocked
        text = BLOCKED_ANSWER
    text = guardrails.mask(text)[0]
    if conv:
        history += [{"role": "user", "content": q.question}, {"role": "assistant", "content": text}]
        await r.set(conv, json.dumps(history, ensure_ascii=False), ex=HISTORY_TTL)
    action = None
    if pending:
        action = Action(id=uuid.uuid4().hex, **pending[-1])
        await r.set(f"action:{action.id}", json.dumps({**action.model_dump(), "key": key,
                                                       "conversation_id": q.conversation_id or trace_id}), ex=ACTION_TTL)
    out = AskOut(answer=text, citations=list(dict.fromkeys(guardrails.CITE.findall(text))), stop=trace["stop"],
                 partial=trace["partial"], pending_action=action, trace_id=trace_id,
                 models=list(dict.fromkeys(trace["models"])), blocked=blocked,
                 usage=Usage(tokens_in=trace["tokens_in"], tokens_out=trace["tokens_out"], usd=round(trace["usd"], 6)))
    if ck and not blocked and cacheable(trace, pending):
        async with r.pipeline(transaction=True) as p:
            await p.set(ck, out.model_dump_json(), ex=CACHE_TTL).set("stale:" + ck, out.model_dump_json(),
                                                                      ex=STALE_TTL).execute()
    return out


# ---------------------------------------------------------------- endpoints

@app.get("/health")
async def health():
    return {"ok": True}


@app.get("/metrics", response_class=PlainTextResponse)
async def metrics(r=Depends(get_redis)):
    """Prometheus text format. Latency: request_seconds, ttft_seconds. Traffic: http_requests_total.
    Errors: http_requests_total by status, provider_errors_total, fallback_total, guardrail_blocks_total,
    answers_total{idk}. Saturation: rate_limited_total, budget_exhausted_total, budget_used_usd, jobs_running."""
    return await obs.render(r, KEYS)


async def funded(key=Depends(limited), r=Depends(get_redis)) -> str:
    """Budget checked as a dependency: it runs before a stream starts, so a spent key gets a real 429, not a 200
    stream with an error event. answer() checks again and caps the run at what is left."""
    await budget_left(r, key)
    return key


@app.post("/ask", response_model=AskOut)
async def ask(key=Depends(funded), q: AskIn = Depends(screened), llm=Depends(get_llm), box=Depends(get_box), r=Depends(get_redis),
              faults=Depends(get_faults), x_no_cache: str | None = Header(None)):
    return await answer(q, key, llm, box, r, faults, use_cache=x_no_cache is None)


@app.post("/ask/stream", response_class=EventSourceResponse)
async def ask_stream(key=Depends(funded), q: AskIn = Depends(screened), llm=Depends(get_llm), box=Depends(get_box), r=Depends(get_redis),
                     faults=Depends(get_faults), x_no_cache: str | None = Header(None)):
    """Events: tool {name, status, ms}, token "text", then done (AskOut) or error {detail}."""
    events: asyncio.Queue = asyncio.Queue()

    async def emit(event, data):
        await events.put((event, data))

    async def run():
        try:
            out = await answer(q, key, llm, box, r, faults, emit, use_cache=x_no_cache is None)
            await events.put(("done", out.model_dump()))
        except HTTPException as e:       # headers are sent already: the status travels inside the event
            await events.put(("error", {"status": e.status_code, "detail": e.detail, **(e.headers or {})}))
        except Exception as e:  # noqa: BLE001 - the stream ends with an error event, never a cut connection
            await events.put(("error", {"status": 500, "detail": f"{type(e).__name__}"}))

    task = asyncio.create_task(run())
    try:
        while True:
            event, data = await events.get()
            yield ServerSentEvent(event=event, data=data)
            if event in ("done", "error"):
                break
    finally:
        task.cancel()                    # client went away: stop paying for the model


@app.post("/actions/{action_id}/confirm")
async def confirm_action(action_id: str, key=Depends(limited), r=Depends(get_redis)):
    raw = await r.get(f"action:{action_id}")
    a = json.loads(raw) if raw else None
    # Owner check before the delete: a foreign key must not be able to burn someone's action.
    # DEL is atomic and returns 1 to one caller only, so two parallel confirms cannot both send.
    if not a or a["key"] != key or not await r.delete(f"action:{action_id}"):
        raise HTTPException(404, "no such pending action (expired, already confirmed, or not yours)")
    if a["tool"] not in tools.SIDE_EFFECTS:
        raise HTTPException(400, f"{a['tool']} needs no confirmation")
    out = await asyncio.to_thread(tools.send_message, tools.MessageArgs(**a["args"]), a["conversation_id"])
    return {"action_id": action_id, **out}


@app.post("/jobs/eval", status_code=202)
async def start_eval(j: JobIn, bg: BackgroundTasks, key=Depends(limited), r=Depends(get_redis)):
    tasks = json.loads((agent.ROOT / "evals" / "agent_tasks.json").read_text(encoding="utf-8"))
    only = {x for x in j.only.split(",") if x}
    n = sum(1 for t in tasks if not only or t["id"] in only or t["kind"] in only) * j.runs
    if not n:
        raise HTTPException(422, f"no eval tasks match only={j.only!r}")
    cost = n * JOB_USD
    await budget_left(r, key, need=cost)
    await spend(r, key, cost)            # ponytail: estimate charged up front, the job's real usage is not reconciled
    job_id = uuid.uuid4().hex
    await r.hset(f"job:{job_id}", mapping={"status": "queued", "key": key, "done": 0, "heartbeat": time.time()})
    bg.add_task(run_eval_job, r, job_id, j)
    return {"job_id": job_id, "status_url": f"/jobs/{job_id}"}


@app.get("/jobs/{job_id}")
async def job_status(job_id: str, key=Depends(api_key), r=Depends(get_redis)):
    job = await r.hgetall(f"job:{job_id}")
    if not job or job["key"] != key:
        raise HTTPException(404, "no such job")
    if job["status"] in ("queued", "running") and time.time() - float(job["heartbeat"]) > JOB_STALE:
        job["status"] = "lost"           # BackgroundTasks live in the server process: a restart kills the job
    job.pop("key")
    return {"job_id": job_id, **job}


async def run_eval_job(r, job_id: str, j: JobIn):
    """agent_evals.py in a subprocess: its globals (tools.STATE, the outbox) stay out of the server's.
    One line per finished task = one heartbeat."""
    key = f"job:{job_id}"
    cmd = [*EVAL_CMD, "--runs", str(j.runs), "--tag", f"job-{job_id[:8]}", *(["--only", j.only] if j.only else [])]
    await r.hset(key, mapping={"status": "running", "heartbeat": time.time()})
    proc = await asyncio.create_subprocess_exec(*cmd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
    done, summary = 0, ""
    async for raw in proc.stdout:
        line = raw.decode(errors="replace").strip()
        if re.match(r"^r\d+ ", line):
            done += 1
        elif line.startswith("pass "):
            summary = line
        await r.hset(key, mapping={"done": done, "heartbeat": time.time()})
    code = await proc.wait()
    await r.hset(key, mapping={"status": "done" if code == 0 else "failed", "result": summary or f"exit {code}",
                               "heartbeat": time.time()})
    await r.expire(key, 86400)
