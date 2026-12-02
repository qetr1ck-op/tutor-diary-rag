# AGENTS.md

Instructions for coding agents (Claude Code) in this repo.

## What this is

Course project, 3 slices on one corpus (an anonymized tutor diary of a real child):
- HW2 (tag `hw2`): RAG + evals. `ingest.py` → `search.py` → `rag.py` → `evals.py`, `main.py` runs all.
- HW3: agent over the same corpus. `agent.py` (loop, limits, guard), `tools.py` (local tools + schemas + fault wrapper), `mcp_server.py` (school MCP server, read-only), `memory.py` (long-term memory + feedback), `agent_evals.py` (task set).

## Rules

- Privacy first: never commit `data/raw/`, never write a real name anywhere. New names go into `data/raw/names.json`.
- Never create git commits. The author commits.
- Keys only in `.env`; `.env.example` lists them.
- Python 3.10+ syntax, no new dependencies without asking. Stdlib and what's in `requirements.txt` first.
- Prompts and tool descriptions live in `prompts/` with a version suffix. Any change = new version + a `prompts/CHANGELOG.md` entry, never edit a released version.
- Side effects (`send_message`) are gated in code (`guard()` in `agent.py`), never only in a prompt.
- MCP server: read-only, no paths/SQL/shell from arguments, access decided by env (`ALLOWED_CLASS`), never by a tool argument.
- Comments only where logic isn't obvious. No docstrings that repeat the signature.

## Checks

- `python test_agent.py`: offline, no API key, run after any change to agent/tools/memory/server.
- `python agent_evals.py --runs 3`: paid, only when asked.
- Run only the checks the change affects.

## Workflow log

Every coding-agent episode worth reflecting on goes into `REFLECTION.md` as it happens (asked / did well / rewritten / why), not reconstructed at the end.
