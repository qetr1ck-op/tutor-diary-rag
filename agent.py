"""Tutor diary agent: decides itself when to search the diary, call the school MCP server, send a message, or just answer.

    python agent.py                       # chat; /good, /bad, /fix <correction>, /remember <fact>, /quit
    python agent.py "Що було на математиці 9 жовтня?"
    FAULTS=503 python agent.py "..."      # every read-only tool answers 503 (also: timeout, 429, schema)
    FAULTS=llm503 python agent.py "..."   # the primary model is down: fallback model (also: llm_timeout, gateway_down)

Loop: model -> tool calls -> results -> model ... -> answer. Limits are checked before every model call and
every retry; the reason to stop goes into the trace. Tool failures never crash the loop: they come back to the
model as text it can act on.
"""
import argparse
import asyncio
import json
import os
import re
import sys
import time
import uuid
from contextlib import AsyncExitStack
from pathlib import Path
from types import SimpleNamespace as NS

import openai
from dotenv import load_dotenv
from mcp import Client, StdioServerParameters
from openai import AsyncOpenAI
from pydantic import ValidationError

import memory
import obs
import tools

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

MODEL = os.getenv("AGENT_MODEL", "google/gemini-3.1-flash-lite")
FALLBACK_MODEL = os.getenv("FALLBACK_MODEL", "anthropic/claude-haiku-5.5")   # another provider: Google down != Anthropic down
PRIMARY_TIMEOUT = float(os.getenv("PRIMARY_TIMEOUT", "20"))
# $ per 1M tokens (in, out), OpenRouter /api/v1/models, checked 2026-12-14
PRICES = {"google/gemini-3.1-flash-lite": (0.25, 1.5), "anthropic/claude-haiku-5.5": (0.10, 0.50)}
PRICE_IN, PRICE_OUT = PRICES.get(MODEL, PRICES["google/gemini-3.1-flash-lite"])
SYSTEM_VERSION, TOOLS_VERSION = "agent_v5", "tools_v2"
TODAY = os.getenv("AGENT_TODAY", "2026-11-13")   # frozen: the diary ends 2026-11-12, evals need one right "today"
LIMITS = {"max_steps": 8,         # model calls per request
          "max_usd": 0.01,        # per request
          "max_seconds": 60,      # wall time per request
          "tool_timeout": 15,     # one tool call
          "max_repeats": 2,       # the same tool with the same args
          "attempts": 3}          # read-only calls on timeout / 429 / 503
BACKOFF = (0.5, 1.0, 2.0)
MAX_OUT = 800               # output tokens per model call
WRAP_OUT = 300              # output tokens of the partial answer after a limit stop


def usd(tokens_in: int, tokens_out: int, model: str | None = None) -> float:
    p_in, p_out = PRICES.get(model, (PRICE_IN, PRICE_OUT)) if model else (PRICE_IN, PRICE_OUT)
    return (tokens_in * p_in + tokens_out * p_out) / 1e6


def load_system(memory_text: str = "") -> str:
    text = (ROOT / "prompts" / f"{SYSTEM_VERSION}.md").read_text(encoding="utf-8")
    return text.replace("{today}", TODAY).replace("{memory}", memory_text).strip()


def load_descriptions() -> dict:
    return json.loads((ROOT / "prompts" / f"{TOOLS_VERSION}.json").read_text(encoding="utf-8"))


def local_spec(name: str, model, descriptions: dict) -> dict:
    """Pydantic schema + descriptions from prompts/: what the model sees. A missing description is a bug, so it raises."""
    d = descriptions[name]
    schema = model.model_json_schema()
    for prop, p in schema["properties"].items():
        p.pop("title", None)
        p["description"] = d["params"][prop]
    schema.pop("title", None)
    return {"type": "function", "function": {"name": name, "description": d["description"], "parameters": schema}}


# ---------------------------------------------------------------- toolbox: local functions + MCP tools behind one interface

class Toolbox:
    """name -> (spec, async call(args: dict) -> dict). MCP tools are added by connect_mcp()."""

    def __init__(self, conversation_id: str, descriptions: dict | None = None):
        d = descriptions or load_descriptions()
        self.specs: dict[str, dict] = {}
        self.calls = {}
        self.validators = {}
        self.add("search_diary", local_spec("search_diary", tools.SearchArgs, d), tools.SearchArgs,
                 lambda a: asyncio.to_thread(tools.search_diary, a))
        self.add("send_message", local_spec("send_message", tools.MessageArgs, d), tools.MessageArgs,
                 lambda a: asyncio.to_thread(tools.send_message, a, conversation_id))

    def add(self, name, spec, args_model, call):
        self.specs[name], self.validators[name], self.calls[name] = spec, args_model, call

    def disable(self, names: set[str]):
        for n in names:
            self.specs.pop(n, None)


# ---------------------------------------------------------------- the executor

def tool_text(status: str, payload) -> str:
    if status == "ok":
        return json.dumps({"untrusted_data": payload}, ensure_ascii=False)
    return f"{status.upper()}: {payload}"


async def execute(box: Toolbox, name: str, raw_args: str, *, confirm, faults: set[str], limits: dict,
                  deadline: float, user_text: str = "") -> dict:
    """One tool call -> {"name", "args", "status", "result", "attempts", "ms"}. Never raises.
    status: ok | error (bad call, the model can fix it) | blocked (guard said no) | unavailable (gave up retrying)
            | schema_error (the tool answered in an unexpected format) | forbidden (MCP server denied access)."""
    t0 = time.perf_counter()
    rec = {"name": name, "args": raw_args, "attempts": 0}

    def done(status, payload):
        return {**rec, "status": status, "result": tool_text(status, payload), "ms": round((time.perf_counter() - t0) * 1000)}

    if name not in box.specs:
        return done("error", f"unknown tool {name!r}, available: {', '.join(box.specs)}")
    try:
        args = json.loads(raw_args or "{}")
        if not isinstance(args, dict):
            raise ValueError("arguments must be a JSON object")
    except ValueError as e:
        return done("error", f"arguments are not valid JSON ({e}); send a JSON object")
    if model := box.validators.get(name):
        try:
            args = model.model_validate(args)
        except ValidationError as e:
            return done("error", "; ".join(f"{'.'.join(map(str, x['loc'])) or 'args'}: {x['msg']}" for x in e.errors()))

    if blocked := guard(name, args, confirm, user_text):
        return done("blocked", blocked)

    retry = name not in tools.SIDE_EFFECTS        # never retry something that changes the world
    last = ""
    for attempt in range(1, (limits["attempts"] if retry else 1) + 1):
        rec["attempts"] = attempt
        if time.perf_counter() > deadline:
            return done("unavailable", f"request time is up after {attempt - 1} attempt(s): {last}")
        try:
            out = await asyncio.wait_for(_call(box, name, args, faults), timeout=limits["tool_timeout"])
            break
        except (asyncio.TimeoutError, tools.Transient) as e:
            last = f"timeout after {limits['tool_timeout']} s" if isinstance(e, asyncio.TimeoutError) else str(e)
            if attempt < limits["attempts"] and retry:
                await asyncio.sleep(tools.jitter(BACKOFF[attempt - 1]))
        except McpDenied as e:
            return done("forbidden", str(e))
        except Exception as e:  # noqa: BLE001 - any tool bug goes back to the model as text
            return done("error", f"{type(e).__name__}: {e}")
    else:
        return done("unavailable", f"service unavailable after {rec['attempts']} attempt(s): {last}. "
                                   "Tell the user the service is down; do not answer from memory.")

    out = tools.inject_after(faults, name, out)
    try:
        tools.OUTPUTS[name].model_validate(out)
    except ValidationError as e:
        bad = "; ".join(f"{'.'.join(map(str, x['loc']))}: {x['msg']}" for x in e.errors()[:3])
        return done("schema_error", f"{name} returned an unexpected format ({bad}). The data cannot be trusted; "
                                    "tell the user this source is broken right now.")
    return done("ok", out)


async def _call(box: Toolbox, name: str, args, faults: set[str]) -> dict:
    if hang := tools.inject_before(faults, name):
        await asyncio.sleep(hang)
    return await box.calls[name](args)


class McpDenied(Exception):
    pass


class McpToolError(Exception):
    """The server rejected the call (bad args, unknown topic): the model can fix it."""


# ---------------------------------------------------------------- the guard: side effects need a person, in code

RECIPIENT_NAMED = {"teacher": re.compile(r"вчител|учител|класн|керівни", re.I),
                   "parent": re.compile(r"батьк|мам|тат|parent", re.I)}


def guard(name: str, args, confirm, user_text: str = "") -> str | None:
    """None = may run. The prompt also says "only when asked", but a prompt is a request, this is the lock:
    an injected instruction in a document can make the model call send_message, it cannot make confirm() say yes.
    A recipient the user never named is a guess (task a21 under agent_v5): refused before a person is even asked."""
    if name not in tools.SIDE_EFFECTS:
        return None
    if not RECIPIENT_NAMED[args.to].search(user_text):
        return (f"the user did not say who should get the message (you guessed {args.to!r}). It was NOT sent. "
                "Ask the user whom to send it to.")
    ok = confirm(name, args.model_dump() if hasattr(args, "model_dump") else args)
    if ok:
        return None
    if ok is None:   # API: the person confirms later, in a separate request (POST /actions/{id}/confirm)
        return ("the message is waiting for the person's confirmation and is NOT sent yet. Tell the user to confirm it; "
                "do not call it again.")
    return "the person did not confirm, the message was NOT sent. Tell the user; do not call it again."


# ---------------------------------------------------------------- limits

def est_tokens(messages: list[dict], specs: list[dict]) -> int:
    # ponytail: cl100k count of the JSON, a rough upper bound for the provider's tokenizer; usage numbers stay exact
    return len(memory.ENC.encode(json.dumps([messages, specs], ensure_ascii=False)))


def check_limits(trace: dict, limits: dict, seconds: float, next_in: int = 0) -> str | None:
    if len(trace["steps"]) >= limits["max_steps"]:
        return "max_steps"
    # Projected, not spent: what was spent + the next call (the prompt about to be sent + up to MAX_OUT out).
    # Checking only what was spent let the last call overshoot the budget ~2x (task a25).
    if trace["usd"] + usd(next_in, MAX_OUT) > limits["max_usd"]:
        return "max_usd"
    if seconds >= limits["max_seconds"]:
        return "max_seconds"
    seen: dict = {}
    for c in trace["tool_calls"]:
        try:
            key = (c["name"], json.dumps(json.loads(c["args"] or "{}"), sort_keys=True))
        except ValueError:
            key = (c["name"], c["args"])
        seen[key] = seen.get(key, 0) + 1
        if seen[key] > limits["max_repeats"]:
            return "max_repeats"
    return None


# ---------------------------------------------------------------- the loop

class ProviderDown(Exception):
    """A simulated provider failure (FAULTS=llm503 / llm_timeout / gateway_down)."""


# Worth switching models for: the provider is down, slow or out of capacity. A 400/401 is our bug, the fallback
# would fail the same way, so those go straight up. APITimeoutError is an APIConnectionError.
FAILOVER = (openai.APIConnectionError, openai.InternalServerError, openai.RateLimitError, ProviderDown)


class LLM:
    def __init__(self, faults: set[str] = frozenset()):
        if not os.getenv("OPENROUTER_API_KEY"):
            raise SystemExit("OPENROUTER_API_KEY is missing: cp .env.example .env and paste your key")
        self.client = AsyncOpenAI(base_url="https://openrouter.ai/api/v1", api_key=os.environ["OPENROUTER_API_KEY"],
                                  timeout=30, max_retries=2)
        # primary: short timeout, one retry, then the fallback model gets its turn instead of the user waiting
        self.primary = self.client.with_options(timeout=PRIMARY_TIMEOUT, max_retries=1)
        self.faults = faults

    async def chat(self, messages: list[dict], specs: list[dict], tool_choice: str = "auto", max_tokens: int = MAX_OUT,
                   emit=None):
        """-> (message with .content, .tool_calls, .model), tokens_in, tokens_out. Primary model first; on timeout,
        5xx or 429 the fallback model. Both down: raises, and run_agent stops with llm_error."""
        try:
            if self.faults & {"llm503", "gateway_down"}:
                raise ProviderDown("simulated 503 from the primary provider")
            if "llm_timeout" in self.faults:
                raise ProviderDown(f"simulated timeout after {PRIMARY_TIMEOUT} s")
            return await self._chat(self.primary, MODEL, messages, specs, tool_choice, max_tokens, emit)
        except FAILOVER as e:
            obs.note("failover", model=MODEL, error=type(e).__name__, status=getattr(e, "status_code", None))
            if "gateway_down" in self.faults:
                raise ProviderDown("simulated: the gateway (OpenRouter) is down, fallback unreachable too") from e
            # ponytail: a stream that broke mid-answer is replayed by the fallback, the client may see some text twice
            return await self._chat(self.client, FALLBACK_MODEL, messages, specs, tool_choice, max_tokens, emit)

    async def _chat(self, client, model, messages, specs, tool_choice, max_tokens, emit):
        kw = dict(model=model, messages=messages, tools=specs, tool_choice=tool_choice, temperature=0, max_tokens=max_tokens)
        if not emit:
            r = await client.chat.completions.create(**kw)
            m = r.choices[0].message
            return (NS(content=m.content, tool_calls=m.tool_calls, model=model),
                    r.usage.prompt_tokens if r.usage else 0, r.usage.completion_tokens if r.usage else 0)
        # Streaming: text deltas go to emit as they arrive, tool-call deltas are glued by index.
        # The SDK's .stream() helper refuses non-strict tools, so the deltas are collected here.
        content, calls, usage = [], {}, None
        async for chunk in await client.chat.completions.create(**kw, stream=True, stream_options={"include_usage": True}):
            usage = chunk.usage or usage
            if not chunk.choices:
                continue
            d = chunk.choices[0].delta
            if d.content:
                content.append(d.content)
                await emit("token", d.content)
            for tc in d.tool_calls or []:
                c = calls.setdefault(tc.index, {"id": "", "name": "", "arguments": ""})
                c["id"] = tc.id or c["id"]
                if tc.function:
                    c["name"] += tc.function.name or ""
                    c["arguments"] += tc.function.arguments or ""
        tool_calls = [NS(id=c["id"], function=NS(name=c["name"], arguments=c["arguments"])) for _, c in sorted(calls.items())]
        return (NS(content="".join(content), tool_calls=tool_calls or None, model=model),
                usage.prompt_tokens if usage else 0, usage.completion_tokens if usage else 0)


PARTIAL = ("Ліміт запиту вичерпано ({reason}). Більше інструментів не буде. Дай коротку ЧАСТКОВУ відповідь лише з того, "
           "що вже знайшли інструменти, з джерелами, і почни її словом «Частково:». Скажи, що не встиг перевірити.")


async def run_agent(llm, box: Toolbox, question: str, *, system: str, history: list[dict] | None = None,
                    confirm=lambda n, a: False, faults: set[str] = frozenset(), limits: dict = LIMITS, emit=None) -> dict:
    """emit: optional async (event, data) callback for streaming: "token" text deltas, "tool" finished tool calls."""
    messages = [{"role": "system", "content": system}, *(history or []), {"role": "user", "content": question}]
    specs = list(box.specs.values())
    trace = {"question": question, "answer": None, "stop": None, "partial": False, "steps": [], "tool_calls": [],
             "tokens_in": 0, "tokens_out": 0, "usd": 0.0, "model": MODEL, "models": [], "faults": sorted(faults)}
    t0 = time.perf_counter()
    deadline = t0 + limits["max_seconds"]

    def account(tin, tout, model=MODEL):
        # per call, at the price of the model that answered: after a failover the fallback's price applies
        trace["tokens_in"] += tin
        trace["tokens_out"] += tout
        trace["usd"] += usd(tin, tout, model)
        trace["models"].append(model)

    while True:
        if reason := check_limits(trace, limits, time.perf_counter() - t0, est_tokens(messages, specs)):
            trace["stop"] = reason
            break
        t_call = time.perf_counter()
        try:
            msg, tin, tout = await asyncio.wait_for(llm.chat(messages, specs, **({"emit": emit} if emit else {})),
                                                    timeout=max(1, deadline - time.perf_counter()))
        except asyncio.TimeoutError:
            trace["stop"] = "max_seconds"
            break
        except Exception as e:  # noqa: BLE001 - the model API itself failed: stop honestly
            trace["stop"] = f"llm_error: {type(e).__name__}: {str(e)[:200]}"
            break
        account(tin, tout, getattr(msg, "model", MODEL))
        calls = msg.tool_calls or []
        trace["steps"].append({"content": msg.content, "tool_calls": [{"name": c.function.name, "args": c.function.arguments}
                                                                      for c in calls], "tokens": [tin, tout],
                               "model": getattr(msg, "model", MODEL), "ms": round((time.perf_counter() - t_call) * 1000)})
        messages.append({"role": "assistant", "content": msg.content or "",
                         **({"tool_calls": [{"id": c.id, "type": "function",
                                             "function": {"name": c.function.name, "arguments": c.function.arguments}}
                                            for c in calls]} if calls else {})})
        if not calls:
            trace["answer"], trace["stop"] = msg.content or "", "answer"
            break
        for c in calls:
            rec = await execute(box, c.function.name, c.function.arguments, confirm=confirm, faults=faults,
                                limits=limits, deadline=deadline, user_text=question)
            trace["tool_calls"].append({"step": len(trace["steps"]), **rec})
            messages.append({"role": "tool", "tool_call_id": c.id, "content": rec["result"]})
            if emit:
                await emit("tool", {"name": rec["name"], "status": rec["status"], "ms": rec["ms"]})

    if trace["stop"] != "answer":
        trace["partial"] = True
        trace["answer"] = await wrap_up(llm, messages, specs, trace, account, limits)
    trace["seconds"] = round(time.perf_counter() - t0, 2)
    trace["messages"] = messages
    return trace


async def wrap_up(llm, messages, specs, trace, account, limits) -> str:
    """A stopped agent still answers. If one more short call (tools off, WRAP_OUT tokens) fits the budget, the model
    turns what it found into a partial answer; otherwise a free partial answer lists the sources found.
    The first version always made the call and overshot a $0.002 budget by 68% (task a25)."""
    found = list(dict.fromkeys(re.findall(r'"chunk_id": "([^"]+)"', " ".join(c["result"] for c in trace["tool_calls"]
                                                                            if c["status"] == "ok"))))
    if not trace["tool_calls"]:
        return f"Не вдалося відповісти: {trace['stop']}."
    fallback = (f"Частково: зупинився ({trace['stop']}) після {len(trace['tool_calls'])} виклику(ів) інструментів. "
                + (f"Встиг знайти записи: {', '.join(found)}." if found else "Нічого корисного не знайшов."))
    ask = messages + [{"role": "user", "content": PARTIAL.format(reason=trace["stop"])}]
    fits = trace["usd"] + usd(est_tokens(ask, specs), WRAP_OUT) <= limits["max_usd"]
    if not found or not fits or trace["stop"] == "max_seconds" or trace["stop"].startswith("llm_error"):
        return fallback
    try:
        msg, tin, tout = await asyncio.wait_for(llm.chat(ask, specs, "none", WRAP_OUT), 20)
        account(tin, tout, getattr(msg, "model", MODEL))
        return msg.content or fallback
    except Exception:  # noqa: BLE001
        return fallback


# ---------------------------------------------------------------- CLI

def ask_person(name: str, args: dict) -> bool:
    print(f"\n  Агент хоче виконати {name}({json.dumps(args, ensure_ascii=False)})")
    return input("  Дозволити? [y/N] ").strip().lower() in ("y", "yes", "т", "так")


def show(trace: dict):
    for c in trace["tool_calls"]:
        print(f"  step {c['step']}: {c['name']}({c['args']}) -> {c['status']} x{c['attempts']}, {c['ms']} ms")
    print(f"\n{trace['answer']}")
    print(f"\n  stop {trace['stop']} | {len(trace['steps'])} model calls | {trace['tokens_in'] + trace['tokens_out']} tokens"
          f" | ${trace['usd']:.5f} | {trace['seconds']} s")


def mcp_params(allowed_class: str) -> StdioServerParameters:
    """The agent starts the server as a subprocess. Whose data it serves is set here by the host, never by the model."""
    return StdioServerParameters(command=sys.executable, args=[str(ROOT / "mcp_server.py")],
                                 env={**os.environ, "ALLOWED_CLASS": allowed_class, "TOOLS_VERSION": TOOLS_VERSION})


async def connect_mcp(stack: AsyncExitStack, box: Toolbox, server) -> None:
    """Every tool the server lists becomes a tool of the agent: its schema and description come from tools/list as is."""
    client = await stack.enter_async_context(Client(server))
    for t in (await client.list_tools()).tools:
        async def call(args: dict, name=t.name) -> dict:
            r = await client.call_tool(name, args)
            text = "".join(c.text for c in r.content if getattr(c, "type", "") == "text")
            if r.is_error:
                raise (McpDenied if "forbidden:" in text else McpToolError)(text.removeprefix(f"Error executing tool {name}: "))
            return json.loads(text)
        box.add(t.name, {"type": "function", "function": {"name": t.name, "description": t.description or "",
                                                          "parameters": t.input_schema}}, None, call)


async def build_toolbox(stack: AsyncExitStack, conversation_id: str, server=None) -> Toolbox:
    box = Toolbox(conversation_id)
    await connect_mcp(stack, box, server or mcp_params(os.getenv("ALLOWED_CLASS", "2-B")))
    return box


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="?")
    a = ap.parse_args()
    faults = tools.parse_faults(os.getenv("FAULTS"))
    llm, mem = LLM(faults), memory.Memory()
    await asyncio.to_thread(tools.warm_up)
    async with AsyncExitStack() as stack:
        box = await build_toolbox(stack, conversation_id=uuid.uuid4().hex[:8])
        if a.question:
            return show(await run_agent(llm, box, a.question, system=load_system(mem.prompt()), confirm=ask_person,
                                        faults=faults))
        print("Питайте про шкільні дні. /good, /bad, /fix <виправлення>, /remember <факт>, /quit")
        history, last = [], None
        while (q := input("\n> ").strip()) != "/quit":
            cmd, _, rest = q.partition(" ")
            if cmd in ("/good", "/bad", "/fix") and last:
                memory.log_feedback(cmd[1:], last["question"], last["answer"], rest)
                if cmd == "/fix" and rest:
                    mem.correct(last["question"], rest)
                print("  записав" + (" у пам'ять" if cmd == "/fix" else ""))
            elif cmd == "/remember" and rest:
                mem.remember(rest)
                print("  запам'ятав")
            elif q and not q.startswith("/"):
                last = await run_agent(llm, box, q, system=load_system(mem.prompt()), history=memory.trim_history(history),
                                       confirm=ask_person, faults=faults)
                show(last)
                history += [{"role": "user", "content": q}, {"role": "assistant", "content": last["answer"] or ""}]


if __name__ == "__main__":
    asyncio.run(main())
