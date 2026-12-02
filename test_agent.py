"""Offline checks of the agent's guards: no API key, no models. python test_agent.py"""
import asyncio
import json
import os
import tempfile
import time
from types import SimpleNamespace as NS

os.environ["AGENT_STATE"] = tempfile.mkdtemp()

import agent  # noqa: E402
import tools  # noqa: E402

LIM = {**agent.LIMITS, "tool_timeout": 0.2}
BACKOFF0 = (0, 0, 0)


class FakeLLM:
    """Plays back a script: each item is a list of (tool, args) calls, or a string = final answer."""

    def __init__(self, script):
        self.script, self.seen = list(script), []

    async def chat(self, messages, specs, tool_choice="auto", max_tokens=800):
        self.seen.append(messages[-1])
        step = self.script.pop(0) if self.script else "done"
        if tool_choice == "none" or isinstance(step, str):
            return NS(content=step if isinstance(step, str) else "Частково: test", tool_calls=None), 100, 10
        calls = [NS(id=f"c{i}", function=NS(name=n, arguments=a if isinstance(a, str) else json.dumps(a)))
                 for i, (n, a) in enumerate(step)]
        return NS(content="", tool_calls=calls), 100, 10


def box(search=None):
    b = agent.Toolbox("conv1")
    hit = {"hits": [{"chunk_id": "daily/2026-10-09#3", "date": "2026-10-09", "section": "Матем.", "text": "x"}], "more": False}

    async def fake_search(a):
        return search(a) if search else hit
    b.calls["search_diary"] = fake_search
    return b


def run(script, b=None, question="надішли вчителю і батькам", **kw):
    agent.BACKOFF = BACKOFF0
    return asyncio.run(agent.run_agent(FakeLLM(script), b or box(), question, system="s", limits=kw.pop("limits", LIM), **kw))


def test_no_tool_answer():
    t = run(["Привіт!"])
    assert t["stop"] == "answer" and t["tool_calls"] == [] and not t["partial"]


def test_bad_args_go_back_to_model():
    t = run([[("search_diary", {"query": "xx", "date_from": "09.10.2026"})], [("search_diary", "{oops")],
             [("nope", {})], "ok"])
    st = [c["status"] for c in t["tool_calls"]]
    assert st == ["error", "error", "error"], st
    assert "date_from" in t["tool_calls"][0]["result"] and t["stop"] == "answer"


def test_step_limit_gives_partial_answer():
    t = run([[("search_diary", {"query": f"q{i}"})] for i in range(20)])
    assert t["stop"] == "max_steps" and t["partial"] and t["answer"].startswith("Частково"), t["stop"]
    assert len(t["steps"]) == LIM["max_steps"] + 0


def test_repeat_limit():
    t = run([[("search_diary", {"query": "same"})]] * 10)
    assert t["stop"] == "max_repeats", t["stop"]


def test_budget_limit():
    t = run([[("search_diary", {"query": f"q{i}"})] for i in range(20)], limits={**LIM, "max_usd": 0.00005})
    assert t["stop"] == "max_usd", t["stop"]


def test_503_retries_then_unavailable():
    t = run([[("search_diary", {"query": "xx"})], "Сервіс недоступний"], faults={"503"})
    c = t["tool_calls"][0]
    assert c["status"] == "unavailable" and c["attempts"] == 3, c


def test_timeout_retries_then_unavailable():
    t0 = time.perf_counter()
    t = run([[("search_diary", {"query": "xx"})], "Сервіс недоступний"], faults={"timeout"})
    c = t["tool_calls"][0]
    assert c["status"] == "unavailable" and c["attempts"] == 3 and "timeout" in c["result"], c
    assert time.perf_counter() - t0 < 2


def test_transient_then_success():
    calls = []

    def flaky(a):
        calls.append(1)
        if len(calls) < 2:
            raise tools.Transient("503 Service Unavailable")
        return {"hits": [], "more": False}
    t = run([[("search_diary", {"query": "xx"})], "ok"], b=box(flaky))
    assert t["tool_calls"][0]["status"] == "ok" and t["tool_calls"][0]["attempts"] == 2


def test_schema_change_is_loud():
    t = run([[("search_diary", {"query": "xx"})], "broken"], faults={"schema"})
    c = t["tool_calls"][0]
    assert c["status"] == "schema_error" and "hits" in c["result"], c


def test_send_needs_confirmation_in_code():
    msg = {"to": "teacher", "text": "Добрий день, завтра Макса не буде."}
    t = run([[("send_message", msg)], "Не надіслано"], confirm=lambda n, a: False)
    assert t["tool_calls"][0]["status"] == "blocked"
    out = tools.STATE / "outbox.jsonl"
    assert not out.exists() or "завтра" not in out.read_text()


def test_send_is_idempotent_and_never_retried():
    msg = {"to": "parent", "text": "Тест ідемпотентності, рядок 1."}
    t = run([[("send_message", msg)], [("send_message", msg)], "ok"], confirm=lambda n, a: True, faults={"503"})
    st = [json.loads(c["result"])["untrusted_data"]["status"] for c in t["tool_calls"]]
    assert st == ["sent", "duplicate"], st
    lines = (tools.STATE / "outbox.jsonl").read_text().splitlines()
    assert sum("ідемпотентності" in line for line in lines) == 1
    assert all(c["attempts"] == 1 for c in t["tool_calls"])


def test_send_missing_recipient_is_rejected():
    t = run([[("send_message", {"text": "Привіт від тьютора"})], "Кому надіслати?"], confirm=lambda n, a: True)
    assert t["tool_calls"][0]["status"] == "error" and "to" in t["tool_calls"][0]["result"]


def run_mcp(script, **kw):
    import mcp_server

    async def go():
        async with agent.AsyncExitStack() as stack:
            b = await agent.build_toolbox(stack, "conv1", server=mcp_server.server)
            return await agent.run_agent(FakeLLM(script), b, "q", system="s", limits=LIM, **kw)
    agent.BACKOFF = BACKOFF0
    return asyncio.run(go())


def test_mcp_timetable_ok():
    t = run_mcp([[("get_timetable", {"date": "2026-11-12"})], "ok"])
    c = t["tool_calls"][0]
    assert c["status"] == "ok" and '"Четвер"' in c["result"], c


def test_mcp_other_class_forbidden():
    t = run_mcp([[("get_timetable", {"date": "2026-11-12", "class_id": "2-A"})], "Немає доступу"])
    c = t["tool_calls"][0]
    assert c["status"] == "forbidden" and "2-A" in c["result"] and "math" not in c["result"], c


def test_mcp_bad_args_rejected_by_server():
    t = run_mcp([[("get_policy", {"topic": "../../etc/passwd"})], [("get_timetable", {"date": "12.11"})], "ok"])
    assert [c["status"] for c in t["tool_calls"]] == ["error", "error"], t["tool_calls"]


def test_mcp_schema_change_is_loud():
    t = run_mcp([[("get_policy", {"topic": "phones"})], "broken"], faults={"schema"})
    assert t["tool_calls"][0]["status"] == "schema_error", t["tool_calls"][0]


def test_memory_fix_overwrite_ttl_and_prompt():
    import memory
    from datetime import timedelta
    m = memory.Memory()
    m.correct("О котрій перекус?", "перекус о 10:30")
    m.correct("о котрій ПЕРЕКУС", "перекус о 10:45")          # same topic: overwrites
    m.remember("звертайся на ти")
    assert len(m.entries) == 2 and "10:45" in m.prompt() and "10:30" not in m.prompt()
    old = (memory.now() - timedelta(days=memory.TTL_DAYS + 1)).isoformat()
    m.entries[0]["at"] = old
    m.path.write_text(json.dumps(m.entries, ensure_ascii=False))
    assert [e["kind"] for e in memory.Memory().entries] == ["fact"]   # expired correction dropped on load
    m2 = memory.Memory()
    m2.correct("О котрій перекус?", "перекус о 10:45")
    assert "10:45" in agent.load_system(m2.prompt()) and "{memory}" not in agent.load_system("")


def test_history_trim_keeps_newest_pairs():
    import memory
    h = [{"role": r, "content": f"{r} {i} " + "слово " * 200} for i in range(10) for r in ("user", "assistant")]
    kept = memory.trim_history(h, budget=1500)
    assert kept and kept[-1] == h[-1] and kept[0]["role"] == "user" and len(kept) < len(h)


def test_send_to_unnamed_recipient_is_blocked_in_code():
    msg = {"to": "teacher", "text": "Макс завтра не прийде до школи."}
    asked = []
    t = run([[("send_message", msg)], "Кому надіслати?"], question="Надішли повідомлення, що Макс завтра не прийде",
            confirm=lambda n, a: asked.append(1) or True)
    assert t["tool_calls"][0]["status"] == "blocked" and "whom" in t["tool_calls"][0]["result"] and not asked


def test_tool_specs_complete():
    for name, spec in agent.Toolbox("x").specs.items():
        f = spec["function"]
        assert len(f["description"].split()) > 20, name
        assert all("description" in p for p in f["parameters"]["properties"].values()), name


if __name__ == "__main__":
    tests = [(n, f) for n, f in globals().items() if n.startswith("test_")]
    for n, f in tests:
        f()
        print(f"ok  {n}")
    print(f"\n{len(tests)} passed")
