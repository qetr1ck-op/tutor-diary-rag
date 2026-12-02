"""School MCP server: timetable and school-wide policies, read-only.

    ALLOWED_CLASS=2-B python mcp_server.py          # stdio; the agent starts it itself, this is for Inspector / Claude Desktop

Restrictions, enforced here and not in any prompt:
- read-only: two tools, both read_only_hint; no writes anywhere.
- fixed data: reads only mcp_data/timetable.json and policies.json, loaded at start; no path, SQL or shell comes in.
- validated input: date is a real date, class_id matches a pattern, topic is an enum.
- access by who started the server (ALLOWED_CLASS), never by an argument: asking for another class is forbidden,
  and the error does not leak that class's data.
Never print() here: stdout is the protocol.
"""
import json
import os
from datetime import date as Date
from pathlib import Path
from typing import Annotated, Literal

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp_types import ToolAnnotations
from pydantic import Field

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "mcp_data"
TIMETABLE = json.loads((DATA / "timetable.json").read_text(encoding="utf-8"))
POLICIES = {k: v for k, v in json.loads((DATA / "policies.json").read_text(encoding="utf-8")).items() if not k.startswith("_")}
# same version as agent.TOOLS_VERSION; the agent passes it in env, this default is for a standalone launch
DESC = json.loads((ROOT / "prompts" / f"{os.getenv('TOOLS_VERSION', 'tools_v2')}.json").read_text(encoding="utf-8"))
ALLOWED_CLASS = os.getenv("ALLOWED_CLASS", "2-B")
WEEKDAYS = ["Понеділок", "Вівторок", "Середа", "Четвер", "П'ятниця", "Субота", "Неділя"]
READ_ONLY = ToolAnnotations(read_only_hint=True, destructive_hint=False, idempotent_hint=True, open_world_hint=False)

server = MCPServer("school")


def p(tool: str, param: str) -> str:
    return DESC[tool]["params"][param]


@server.tool(name="get_timetable", description=DESC["get_timetable"]["description"], annotations=READ_ONLY)
def get_timetable(date: Annotated[Date, Field(description=p("get_timetable", "date"))],
                  class_id: Annotated[str | None, Field(pattern=r"^\d{1,2}-[A-ZА-ЯІЇЄҐ]$",
                                                        description=p("get_timetable", "class_id"))] = None) -> dict:
    cls = class_id or ALLOWED_CLASS
    if cls != ALLOWED_CLASS:
        raise ToolError(f"forbidden: this server serves class {ALLOWED_CLASS} only; class {cls} is not available to you")
    weekday = WEEKDAYS[date.weekday()]
    off = any(start <= date.isoformat() <= end for start, end in TIMETABLE["holidays"])
    subjects = [] if off else TIMETABLE["classes"][cls].get(weekday, [])
    return {"class_id": cls, "date": date.isoformat(), "weekday": weekday,
            "lessons": [{"n": i, "subject": s, "time": TIMETABLE["times"][i - 1]} for i, s in enumerate(subjects, 1)]}


@server.tool(name="get_policy", description=DESC["get_policy"]["description"], annotations=READ_ONLY)
def get_policy(topic: Annotated[Literal["phones", "meals", "absence", "pickup"],
                                Field(description=p("get_policy", "topic"))]) -> dict:
    pol = POLICIES[topic]
    return {"topic": topic, "text": pol["text"], "valid_from": pol["valid_from"]}


if __name__ == "__main__":
    server.run()
