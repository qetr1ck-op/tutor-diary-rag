"""Latency and cost benchmark against a running API (docker compose up).

    python bench.py --tag baseline                    # 20 questions x 3 runs, sequential, first request = cold
    python bench.py --tag c20 --runs 1 --concurrency 20   # 20 clients at once

Client side: TTFT (first token event of /ask/stream) and end-to-end (the done event). Stages come from the server's
trace (logs/trace.jsonl, matched by trace_id): model calls, search (retrieve + rerank), MCP tools, guardrails.
Every request sends X-No-Cache (unless --cache): the benchmark measures the agent, not Redis. Needs RATE_PER_MIN / DAILY_USD high
enough for ~60 requests (see README).
"""
import argparse
import asyncio
import json
import math
import os
import statistics
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "evals" / "results" / "hw4"


def pct(xs: list[float], p: float) -> float:
    """Nearest rank. With 60 samples p99 is the worst but one: reported as is, not smoothed."""
    xs = sorted(xs)
    return xs[max(0, math.ceil(p / 100 * len(xs)) - 1)] if xs else float("nan")


async def one(client: httpx.AsyncClient, question: str, cache: bool = False) -> dict:
    t0 = time.perf_counter()
    ttft, done, event = None, None, None
    async with client.stream("POST", "/ask/stream", json={"question": question},
                             headers={} if cache else {"X-No-Cache": "1"}) as r:
        if r.status_code != 200:
            return {"question": question, "status": r.status_code, "e2e": time.perf_counter() - t0}
        async for line in r.aiter_lines():
            if line.startswith("event: "):
                event = line[7:]
            elif line.startswith("data: "):
                if event == "token" and ttft is None:
                    ttft = time.perf_counter() - t0
                elif event in ("done", "error"):
                    done = {"event": event, **json.loads(line[6:])}
    return {"question": question, "status": 200 if done and done["event"] == "done" else done.get("status"),
            "ttft": ttft, "e2e": time.perf_counter() - t0, "trace_id": done.get("trace_id") if done else None}


def stages(trace: dict) -> dict:
    s = {"model": 0.0, "search": 0.0, "retrieve": 0.0, "rerank": 0.0, "mcp_tools": 0.0, "guard_in": 0.0}
    for sp in trace.get("spans", []):
        n, ms = sp["name"], sp.get("ms") or 0
        if n == "model":
            s["model"] += ms
        elif n == "tool:search_diary":
            s["search"] += ms
        elif n.startswith("tool:"):
            s["mcp_tools"] += ms
        elif n in s:
            s[n] += ms
    s["other"] = max(0.0, trace["ms"] - s["model"] - s["search"] - s["mcp_tools"] - s["guard_in"])
    return s


def summary(rows: list[dict]) -> dict:
    ok = [r for r in rows if r["status"] == 200 and r.get("trace")]
    out = {"n": len(rows), "ok": len(ok), "errors": len(rows) - len(ok)}
    for k in ("ttft", "e2e"):
        xs = [r[k] for r in ok if r.get(k) is not None]
        out[k] = {"p50": round(pct(xs, 50), 3), "p99": round(pct(xs, 99), 3), "mean": round(statistics.mean(xs), 3)}
    for k in ("model", "search", "retrieve", "rerank", "mcp_tools", "guard_in", "other"):
        xs = [r["stages"][k] / 1000 for r in ok]
        out[f"stage_{k}"] = {"p50": round(pct(xs, 50), 3), "p99": round(pct(xs, 99), 3), "mean": round(statistics.mean(xs), 3)}
    usd = [r["trace"]["usd"] for r in ok]
    out["model_calls_per_request"] = round(statistics.mean(len([s for s in r["trace"]["spans"] if s["name"] == "model"])
                                                          for r in ok), 2)
    out["tokens_in_mean"] = round(statistics.mean(r["trace"]["tokens_in"] for r in ok))
    out["tokens_out_mean"] = round(statistics.mean(r["trace"]["tokens_out"] for r in ok))
    out["usd_per_request"] = round(statistics.mean(usd), 6)
    out["usd_per_1000"] = round(1000 * statistics.mean(usd), 3)
    out["idk"] = sum(r["trace"]["idk"] for r in ok)
    out["fallback"] = sum(bool(r["trace"]["failovers"]) for r in ok)
    return out


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--key", default=os.getenv("BENCH_KEY", "dev"))
    ap.add_argument("--questions", type=int, default=20)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--trace", default=str(ROOT / "logs" / "trace.jsonl"))
    ap.add_argument("--cache", action="store_true", help="let the answer cache work (runs 2+ hit it)")
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()

    cases = json.loads((ROOT / "evals" / "testset.json").read_text(encoding="utf-8"))
    questions = list(dict.fromkeys(c["question"] for c in cases))[:a.questions]
    sem, rows = asyncio.Semaphore(a.concurrency), []
    async with httpx.AsyncClient(base_url=a.url, headers={"X-API-Key": a.key}, timeout=120) as client:
        async def run(i, q):
            async with sem:
                return {"run": i, **await one(client, q, a.cache)}
        for i in range(1, a.runs + 1):
            batch = await asyncio.gather(*(run(i, q) for q in questions))
            rows += batch
            print(f"run {i}: {sum(r['status'] == 200 for r in batch)}/{len(batch)} ok, "
                  f"e2e p50 {pct([r['e2e'] for r in batch], 50):.2f} s")

    # The docker bind mount shows new lines to the host with a delay: wait until every trace_id is there.
    want, traces = {r["trace_id"] for r in rows if r.get("trace_id")}, {}
    for _ in range(30):
        traces = {t["trace_id"]: t for t in map(json.loads, Path(a.trace).read_text(encoding="utf-8").splitlines())}
        if want <= traces.keys():
            break
        await asyncio.sleep(1)
    for r in rows:
        if t := traces.get(r.get("trace_id")):
            r["trace"], r["stages"] = t, stages(t)

    cold, warm = rows[:1], rows[1:] if a.concurrency == 1 else rows
    result = {"tag": a.tag, "url": a.url, "questions": len(questions), "runs": a.runs, "concurrency": a.concurrency,
              "date": time.strftime("%Y-%m-%d"), "cold": summary(cold) if a.concurrency == 1 else None,
              "warm": summary(warm), "rows": [{k: v for k, v in r.items() if k != "trace"} for r in rows]}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"bench-{a.tag}.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")

    w = result["warm"]
    print(f"\n{a.tag}: {w['ok']}/{w['n']} ok (warm), concurrency {a.concurrency}")
    if result["cold"]:
        print(f"cold first request: TTFT {result['cold']['ttft']['p50']} s, e2e {result['cold']['e2e']['p50']} s")
    print(f"{'metric':<18}{'p50':>8}{'p99':>8}{'mean':>8}")
    for k in ("ttft", "e2e", *(f"stage_{s}" for s in ("model", "search", "retrieve", "rerank", "mcp_tools", "guard_in",
                                                      "other"))):
        print(f"{k:<18}{w[k]['p50']:>8}{w[k]['p99']:>8}{w[k]['mean']:>8}")
    print(f"model calls/request {w['model_calls_per_request']} | tokens in {w['tokens_in_mean']} out {w['tokens_out_mean']}"
          f" | ${w['usd_per_request']}/request, ${w['usd_per_1000']}/1000 | idk {w['idk']} | fallback {w['fallback']}")
    print(f"written: {(OUT / f'bench-{a.tag}.json').relative_to(ROOT)}")


if __name__ == "__main__":
    asyncio.run(main())
