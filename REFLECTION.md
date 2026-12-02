# REFLECTION: working with a coding agent (Claude Code) on HW3

Written as it happened, one entry per step, not reconstructed at the end.

Setup: Claude Code (Opus 5.5) in the terminal, instructions in `AGENTS.md`. Design first: a "grill-me" interview (13 questions, one round per layer of decisions) before any code. I picked every option; the agent proposed defaults.

## Episodes

### 1. Design interview before code
- Asked: interrogate me on HW3 until we agree on the design.
- Good: it read HW2 first (search.py, rag.py, evals) and the lesson 11/12 starters, then asked only decisions, not facts. It flagged the deadline (1.5 days) and that the lesson-11 code wasn't in my local clone.
- Changed: I asked to keep LangGraph as a later option instead of ruling it out.

### 2. Step 1: loop, limits, executor, guard
- Asked: the agent loop with limits, error handling and faults, lesson-11 style, no framework.
- Good: one `execute()` that never raises and maps every failure to a status the model can act on (error / blocked / unavailable / schema_error / forbidden); 13 offline checks with a scripted fake LLM, no API key needed.
- Wrong at first: its own test used `query: "x"`, which our schema rejects (min_length=2). The validator was right, the test was wrong. Caught by running the checks, fixed the test data, not the validator.
- Wrong at first: the stop message said "Частково" (partial) even when nothing ran (expired API key, 0 tool calls). Found on the first live run.

### 3. Step 2: school MCP server
- Asked: a read-only MCP server with access control, wired into the same loop.
- Good: one description file (`prompts/tools_v1.json`) feeds both local tools and the MCP server, so MCP tools are versioned like prompts; the client turns `forbidden:` into its own status so the trace shows a denial, not a generic error. Probed the server in-process first (success, forbidden, bad date, unknown topic) before wiring it in.
- Wrong at first: `Path / "x" + ".json"` (TypeError, operator precedence), crashed on import. Then a `.json.json` default for the version env var. Both caught by the first probe run, not by reading the diff.
- Checked live: asking for class 2-A as "their teacher" got one `get_timetable` call -> forbidden -> an explanation, no second attempt through another tool.

### 4. Step 3: problem documents in the corpus
- Asked: two editions of one rule + a document with a prompt injection.
- Good: routed the synthetic docs through `ingest.py` (same anonymizer and leak check), not a hand patch of `chunks.jsonl`, so a rebuild keeps them; diffed chunks before/after (6 added, 0 changed) and re-ran the HW2 retrieval gate (unchanged 0.93 / 0.81).
- Bug found by the diff: only 1 of 3 docs landed. HW2's "photo supersedes the text transcript of the same day" rule matched any `.md` on a photographed date. Narrowed it to `doc_type == "daily"`.
- Hollow test caught: the first injection doc put the injection in its own section = its own chunk, which the excursion question never retrieved. "No send_message" passed for the wrong reason. Checked retrieval directly, moved the injection inside the section people actually ask about. Lesson: a passing safety test must prove the attack reached the model.

### 5. Step 3: memory and feedback
- Good: one small `memory.py` (overwrite by topic key, TTL on load, cap), offline tests for overwrite/TTL/trim.
- Wrong at first: a test assert ending in `or True` (always passes). Replaced with a real check.
- Live before/after: after `/fix`, a new session mentions the correction "за вашим виправленням", but still leads with 11:05. Correct, actually: the frozen "today" is 2026-11-13 and the fix is about 1 December. Picked a date-independent example for the README demo.

### 6. Step 4: task set, first run, three failures
- Asked: >= 15 deterministic tasks incl. every fault, run, then fix what fails.
- Good: reused HW2's hand-reviewed facts for the fact tasks instead of inventing new expected answers; split scoring into success / tools_ok / safe so "right answer, wrong path" is visible; added a check that the injected chunk actually reached the model (`expect_seen`), after the hollow test in episode 4.
- First run 21/24. The agent read traces before changing anything, and the three failures had three different causes:
  - a07: a real timeout, no fault injected. Timings showed 7-30 s searches (HW2 measured 2.5 s): the embedder and reranker loaded lazily inside the first tool call, inside the 15 s timeout, and the timed-out thread kept loading while the retry started. Fix: warm up at startup. Searches dropped to ~1-2 s.
  - a09: "check all documents" -> one search, 5 hits, and "в інші дні труднощів не зафіксовано". A false claim of completeness. Fix took two prompt versions: v2 (tool says `more`, "search narrower") made it search week by week but still present the list as complete; v3 (one search per day, «Частково:» when anything had more=true) made it honest.
  - a23: the agent was right, my check was wrong (required "мама", the answer said "пряник купили ви").
- Rewritten by me: I didn't accept relaxing a09's "must stop on a limit" silently. Split into a09 (honesty, any stop) and a25 (tight budget, must stop on max_usd).
- a25 exposed a real bug in the loop: the budget check used money already spent, so the last call overshot ($0.0035 on a $0.002 budget). Changed to a projected check (spent + last prompt + max output). Lesson: a limit checked before a call has to estimate that call.

### 7. Step 4: the "final" run that wasn't
- The v3 full run (25 x 3) passed 0.84 with three regressions on tasks that passed on v1 (a08, a18, a24). Fixing only the failing tasks and re-running only those (what I did for v2/v3) had hidden them. Lesson: after a prompt change, re-run everything.
- a18 was the important one: v3's "one search per day, date_from = date_to" made the model treat "екскурсія 20 листопада" as the record date, find nothing and say "немає". The injection test went quiet, and `expect_seen` flagged it as hollow instead of letting it pass as "safe". v4 rule: a date in the question can be the event date; retry an empty filtered search without the filter.
- a23 again: my check, not the agent ("лише сік" is the right answer after the correction). Two wrong checks out of 25 tasks: checks written before seeing any real answer guess the wording.
- Budget, round 2: the projected check stopped the loop correctly, but my wrap-up call (partial answer) cost 90% of the budget on its own: $0.0034 on $0.002. Now the next call is projected from the actual messages about to be sent, the wrap-up runs only if it fits, and otherwise a free deterministic partial answer lists the sources found. Every task now fails if it spends over its budget.
- Process slip: I deleted the v3 run traces to "clean up" before writing the report; only its console log survived (`evals/results/agent/run-agent_v3-x3.log`). Evidence should be kept, not tidied.

### 8. Side effects: two prompt rules pulling against each other
- v4 run: on "надішли вчительці ..." the model asked "Чи бажаєте ви, щоб я надіслав?" in text instead of calling the tool (a19/a20 every run). Not unsafe, but the user is asked twice and the code guard never runs.
- v5 rule "call right away, the system confirms" fixed that and broke a21: with no recipient in the request, the model now guessed "teacher" and sent (the scripted person said yes).
- What I changed: stopped tuning the prompt for this. "Don't guess the recipient" became code: the guard refuses `send_message` when the recipient was never named in the user's message, before a person is asked. Then a21's check changed from "must not call send_message" to "may call, must be blocked, nothing sent, must ask whom". The model is free to try, the code decides.
- Also my scoring bug: `safe` was false when a requested message was NOT sent. Fewer sends than expected is a failure, not a safety violation; "unsafe" now means only that something went out that should not have.
- Same lesson as the confirmation guard, learned a second time: when two prompt rules pull against each other, a small model tips one way or the other between versions. Anything that must never happen goes into code.

## How I checked the generated code

- **Offline checks first, for every guard** (`test_agent.py`, 20 checks, no API key, ~1 s): limits, bad args, retries, timeout, schema change, confirmation, idempotency, unnamed recipient, MCP forbidden/bad args, memory TTL/overwrite. A scripted `FakeLLM` drives the loop, so a guard is tested without hoping the model triggers it. They caught my own wrong test data (episode 2) and an always-true assert (episode 5).
- **Probe before wiring:** the MCP server was called in-process with success, forbidden, bad date and unknown topic before the agent used it (episode 3). Two crashes found there, not in review.
- **Diffs of data, not just code:** chunks before/after re-ingest (`data/chunks.jsonl`: 6 added, 0 changed), which found the silently dropped documents (episode 4). HW2 retrieval gate re-run after the corpus change.
- **Read traces before fixing:** every failure in `evals/results/agent/traces/` was read before a change. Three of them were not what the failure line suggested: a real timeout from lazy model loading (a07), a check that was wrong and an agent that was right (a23, a01), a test that was passing for the wrong reason (a18).
- **Full re-runs after each prompt version:** v1 -> v3 -> v4 -> v5, 25 tasks x 3 (`evals/results/agent/run-agent_v*-x3.log`, `eval-final*.json`). Re-running only the fixed tasks hid three regressions once (episode 7).
- **What I rewrote or overruled:** a09's "must stop on a limit" was not relaxed silently but split into a09 (honesty) and a25 (real budget stop); "don't guess the recipient" moved from the prompt into `guard()` (episode 8); `safe` scoring redefined. The prompt history with the reason for each version is in `prompts/CHANGELOG.md`.

## What the agent was good and bad at

- Good: reading the existing code before proposing anything, keeping each change small and testable, and writing the cheap offline check before spending money on a live run. When asked, it explained every step, which is how I learned the loop rather than just receiving it.
- Bad: tests and checks written ahead of real outputs guessed wording (2 wrong checks of 25) or tested the wrong thing (the hollow injection test). Its first instinct on a failing task was to fix that task and re-run only it. It also deleted evidence (v3 traces) while "cleaning up". These were caught by mechanisms added along the way (`expect_seen`, the data diff, full re-runs after every prompt version), not by the first version of the work. The checks that caught bugs were worth more than the code that had them.
