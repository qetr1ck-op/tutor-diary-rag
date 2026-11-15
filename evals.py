"""Step 4: RAG evals over evals/testset.json.

    python evals.py --lint             # check the testset itself (no model calls)
    python evals.py                    # answer every case, deterministic scores
    python evals.py --judge            # + LLM judge (correctness) and faithfulness (claims vs fragments)
    python evals.py --judge --gate     # exit 1 when a metric crosses evals/thresholds.json (CI)
    python evals.py --export-labels    # write evals/labels_todo.json from the last run, to grade by hand
    python evals.py --calibrate        # judge vs human labels (evals/labels.json): agreement and Cohen's kappa
"""
import argparse
import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EVALS = ROOT / "evals"
TESTSET, LABELS, THRESHOLDS = EVALS / "testset.json", EVALS / "labels.json", EVALS / "thresholds.json"
LAST_RUN = EVALS / "results" / "last_run.json"
POOL, CALIBRATION = EVALS / "label_pool.json", EVALS / "calibration.json"
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "google/gemini-3.7-flash")
JUDGE_PROMPT = os.getenv("JUDGE_PROMPT", "judge_v2")
KINDS_MIN = 2
LOWER_IS_BETTER = {"false_abstain"}


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.casefold().replace("’", "'").replace("ʼ", "'"))


# ---------------------------------------------------------------- lint

def lint(cases: list[dict], chunks: list[dict]) -> list[str]:
    from search import is_relevant
    problems = [f"duplicate id {i}" for i, n in Counter(c["id"] for c in cases).items() if n > 1]
    problems += [f"kind {k}: only {n} case(s), need {KINDS_MIN}"
                 for k, n in Counter(c["kind"] for c in cases).items() if n < KINDS_MIN]
    for c in cases:
        if c.get("abstain"):
            if c["relevant"] or c["must"]:
                problems.append(f"{c['id']}: abstain case must have no relevant/must")
            continue
        if not c["must"] or not c["relevant"]:
            problems.append(f"{c['id']}: needs relevant and must")
        for rel in c["relevant"]:
            if not any(is_relevant(ch, rel) for ch in chunks):
                problems.append(f"{c['id']}: relevant {rel} matches no chunk")
        if not c.get("reference"):
            problems.append(f"{c['id']}: no reference answer")
    return problems


# ---------------------------------------------------------------- deterministic scores

def score(result: dict, case: dict) -> dict:
    """No model needed: right abstain behaviour, a cited source among the relevant ones, key facts present."""
    from search import is_relevant
    abstain = bool(case.get("abstain"))
    s = {"abstain_ok": result["found"] != abstain}
    if abstain:
        return {**s, "pass": s["abstain_ok"]}
    text = norm(result["answer"] + " " + " ".join(c["text"] for c in result["claims"]))
    cited = {src["chunk_id"]: src for c in result["claims"] for src in c["sources"]}
    s["cited"] = any(is_relevant({"doc_id": v["doc_id"], "section": v["section"], "subject": v.get("subject", "")}, r)
                     for v in cited.values() for r in case["relevant"])
    s["facts"] = all(any(norm(alt) in text for alt in group) for group in case["must"])
    s["forbidden"] = [w for w in case.get("must_not", []) if norm(w) in text]
    s["pass"] = s["abstain_ok"] and s["cited"] and s["facts"] and not s["forbidden"]
    return s


# ---------------------------------------------------------------- LLM judge + faithfulness

def judge(client, result: dict, case: dict) -> dict:
    started = time.perf_counter()
    fragments = "\n\n".join(f"[{c['label']}] {c['text']}" for c in result["context"])
    claims = "\n".join(f"- {c['text']}" for c in result["claims"]) or "(no claims)"
    user = (f"Question: {case['question']}\nReference answer: {case['reference']}\n\n"
            f"System answer: {result['answer']}\nClaims:\n{claims}\n\nFragments:\n{fragments}")
    resp = client.chat.completions.create(
        model=JUDGE_MODEL, temperature=0, max_tokens=8192, response_format={"type": "json_object"},
        messages=[{"role": "system", "content": (ROOT / "prompts" / f"{JUDGE_PROMPT}.md").read_text(encoding="utf-8")},
                  {"role": "user", "content": user}])
    v = json.loads(resp.choices[0].message.content)
    supported = [bool(c.get("supported")) for c in v.get("claims", [])]
    return {"correct": bool(v.get("correct")), "grounded": all(supported) if supported else False,
            "faithfulness": round(sum(supported) / len(supported), 3) if supported else 0.0,
            "unsupported": [c.get("claim") for c in v.get("claims", []) if not c.get("supported")],
            "reason": v.get("reason", ""), "tokens": [resp.usage.prompt_tokens, resp.usage.completion_tokens],
            "ms": round((time.perf_counter() - started) * 1000)}


def verdict(row: dict, case: dict) -> dict:
    """Abstain cases and wrong abstains are decided without the judge: there is nothing to ground."""
    if case.get("abstain") or not row["result"]["found"]:
        ok = row["scores"]["abstain_ok"]
        return {"correct": ok, "grounded": True, "faithfulness": 1.0, "unsupported": [], "reason": "abstain"}
    return row["judge"]


# ---------------------------------------------------------------- metrics, gate, calibration

def metrics(rows: list[dict], cases: dict) -> dict:
    answerable = [r for r in rows if not cases[r["id"]].get("abstain")]
    abstain = [r for r in rows if cases[r["id"]].get("abstain")]
    mean = lambda xs: round(sum(xs) / len(xs), 3) if xs else None
    m = {"pass": mean([r["scores"]["pass"] for r in rows]),
         "abstain": mean([r["scores"]["abstain_ok"] for r in abstain]),
         "false_abstain": mean([not r["result"]["found"] for r in answerable]),
         "cited": mean([r["scores"]["cited"] for r in answerable]),
         "facts": mean([r["scores"]["facts"] and not r["scores"]["forbidden"] for r in answerable]),
         "cost_per_1000": round(sum(r["result"]["cost"] for r in rows) / len(rows) * 1000, 3),
         "failed": [r["id"] for r in rows if not r["scores"]["pass"]]}
    if all("judge" in r for r in rows if not cases[r["id"]].get("abstain") and r["result"]["found"]):
        v = [verdict(r, cases[r["id"]]) for r in rows]
        m["judge"] = mean([x["correct"] for x in v])
        m["grounded"] = mean([x["grounded"] for x in v])
        m["faithfulness"] = mean([x["faithfulness"] for x in v])
    m["by_kind"] = {k: mean([r["scores"]["pass"] for r in rows if cases[r["id"]]["kind"] == k])
                    for k in dict.fromkeys(c["kind"] for c in cases.values())}
    return m


def gate(m: dict) -> list[str]:
    limits = {k: v for k, v in json.loads(THRESHOLDS.read_text()).items() if not k.startswith("_")}
    fails = []
    for k, limit in limits.items():
        if m.get(k) is None:
            continue
        bad = m[k] > limit if k in LOWER_IS_BETTER else m[k] < limit
        if bad:
            fails.append(f"{k} = {m[k]} ({'max' if k in LOWER_IS_BETTER else 'min'} {limit})")
    return fails


def kappa(a: list[bool], b: list[bool]) -> float:
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return round((po - pe) / (1 - pe), 3) if pe < 1 else 1.0


def export_labels(cases: dict, n: int = 16) -> None:
    """A pool of answers to grade by hand, from every saved run (main + weakened variants), so it holds
    wrong answers too: a judge checked only on correct answers proves nothing. Judge verdicts stay out of the file."""
    rows = [r for p in sorted((EVALS / "results").glob("*.json")) if p.stem.startswith(("run_", "last_run"))
            for r in json.loads(p.read_text(encoding="utf-8"))["rows"]
            if r["result"]["found"] and not cases[r["id"]].get("abstain")]
    seen, pool = set(), []
    for r in sorted(rows, key=lambda r: r["scores"]["pass"]):          # failures first
        if r["result"]["answer"] not in seen:
            seen.add(r["result"]["answer"])
            pool.append(r)
    pool = pool[:n]
    todo, sidecar = [], {}
    for i, r in enumerate(pool, 1):
        lid, c = f"a{i:02d}", cases[r["id"]]
        todo.append({"id": lid, "case": r["id"], "question": c["question"], "reference": c["reference"],
                     "answer": r["result"]["answer"], "claims": [x["text"] for x in r["result"]["claims"]],
                     "fragments": [x["text"] for x in r["result"]["context"]], "correct": None, "grounded": None,
                     "note": ""})
        sidecar[lid] = {"case": r["id"], "result": r["result"]}
    (EVALS / "labels_todo.json").write_text(json.dumps(todo, ensure_ascii=False, indent=1), encoding="utf-8")
    POOL.write_text(json.dumps(sidecar, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote evals/labels_todo.json ({len(todo)} answers, {sum(not r['scores']['pass'] for r in pool)} failed "
          f"by the deterministic checks). Fill correct/grounded (true/false), save as evals/labels.json")


def calibrate(client, cases: dict) -> dict:
    """Re-judge the hand-labelled answers with the current judge prompt; agreement and Cohen's kappa per field."""
    labels = [l for l in json.loads(LABELS.read_text(encoding="utf-8")) if l.get("correct") is not None]
    pool = json.loads(POOL.read_text(encoding="utf-8"))
    pairs = {"correct": [], "grounded": []}
    for l in labels:
        v = judge(client, pool[l["id"]]["result"], cases[l["case"]])
        for f in pairs:
            if l.get(f) is not None:
                pairs[f].append((l["id"], bool(l[f]), v[f]))
    return {f: {"n": len(p), "agreement": round(sum(h == j for _, h, j in p) / len(p), 3),
                "kappa": kappa([h for _, h, _ in p], [j for _, _, j in p]),
                "human_true": sum(h for _, h, _ in p), "disagree": [i for i, h, j in p if h != j]}
            for f, p in pairs.items() if p} | {"judge": f"{JUDGE_MODEL} / {JUDGE_PROMPT}"}


def report(rows: list[dict], cases: dict, m: dict, cal: dict | None) -> str:
    keys = [k for k in ("pass", "abstain", "false_abstain", "cited", "facts", "judge", "grounded", "faithfulness",
                        "cost_per_1000") if m.get(k) is not None]
    lines = ["# Eval report", "", "| " + " | ".join(keys) + " |", "|" + "---|" * len(keys),
             "| " + " | ".join(str(m[k]) for k in keys) + " |", "", "By kind: " +
             ", ".join(f"{k} {v}" for k, v in m["by_kind"].items()), ""]
    if cal:
        lines += ["Judge calibration vs human labels: " + "; ".join(
            f"{f}: agreement {c['agreement']}, kappa {c['kappa']} (n={c['n']})" for f, c in cal.items() if isinstance(c, dict)) + f" ({cal.get('judge', '')})", ""]
    lines += ["| id | kind | pass | found | cited | facts | judge | answer |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        s, v = r["scores"], verdict(r, cases[r["id"]]) if "judge" in r or not r["result"]["found"] else {}
        ans = r["result"]["answer"].replace("|", "/").replace("\n", " ")[:120]
        lines.append(f"| {r['id']} | {cases[r['id']]['kind']} | {'✅' if s['pass'] else '❌'} | {r['result']['found']} "
                     f"| {s.get('cited', '')} | {s.get('facts', '')} | {v.get('correct', '')} | {ans} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    for flag in ("--lint", "--judge", "--gate", "--export-labels", "--calibrate"):
        ap.add_argument(flag, action="store_true")
    ap.add_argument("--out", help="save as evals/results/run_<OUT>.json (a variant run, e.g. weak) instead of last_run")
    args = ap.parse_args()
    testset = json.loads(TESTSET.read_text(encoding="utf-8"))
    cases = {c["id"]: c for c in testset}

    if args.lint:
        from search import load_chunks
        problems = lint(testset, load_chunks())
        print("\n".join(problems) or f"testset OK: {len(testset)} cases, kinds {dict(Counter(c['kind'] for c in testset))}")
        sys.exit(1 if problems else 0)

    if args.export_labels:
        export_labels(cases)
        return
    if args.calibrate:
        from rag import RAG
        cal = calibrate(RAG(retriever=False).client, cases)
        CALIBRATION.write_text(json.dumps(cal, ensure_ascii=False, indent=1), encoding="utf-8")
        print(json.dumps(cal, ensure_ascii=False, indent=1))
        return

    from rag import RAG
    rag = RAG()
    client = rag.client
    rows = []
    for c in testset:
        result = rag.ask(c["question"], c.get("filter"))
        row = {"id": c["id"], "result": result, "scores": score(result, c)}
        if args.judge and not c.get("abstain") and result["found"]:
            row["judge"] = judge(client, result, c)
        rows.append(row)
        print(f"{c['id']} {c['kind']:<14} {'PASS' if row['scores']['pass'] else 'FAIL'}  {result['answer'][:90]}",
              file=sys.stderr)
    m = metrics(rows, cases)
    cal = json.loads(CALIBRATION.read_text(encoding="utf-8")) if CALIBRATION.exists() else None
    out = EVALS / "results" / (f"run_{args.out}.json" if args.out else "last_run.json")
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"metrics": m, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    if not args.out:
        (EVALS / "results" / "report.md").write_text(report(rows, cases, m, cal), encoding="utf-8")
    print(json.dumps({k: v for k, v in m.items()}, ensure_ascii=False))
    if args.gate and (fails := gate(m)):
        sys.exit("GATE FAILED: " + "; ".join(fails))


if __name__ == "__main__":
    main()
