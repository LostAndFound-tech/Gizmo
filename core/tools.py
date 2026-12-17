"""
core/tools.py
Tools defined as markdown files. Drop a .md file in the tools/ folder and it is live on the
next message (the folder is rescanned whenever a file changes, no restart needed).

File format:

    ---
    name: checkin                 # optional, defaults to the file name; a-z 0-9 _ -
    description: One line telling the router when this tool is useful.
    mode: auto                    # auto = router decides per message | always = runs on every message
    model: some/model-id          # optional, defaults to CHAT_MODEL
    temperature: 0.4              # optional
    max_tokens: 300               # optional
    ---
    Everything below the frontmatter is the tool's system prompt. The tool receives the
    user's message (plus a little recent history) and returns text.

How tools are used (see core/agent_simple.py):
    - "always" tools run on every message.
    - "auto" tools are offered to a small router call that picks zero to two of them.
    - Whatever the chosen tools return is handed to the main reply as private notes.
    - A message that starts with /toolname runs that tool directly and returns its output.

Environment:
    TOOLS_DIR      default: <project>/tools
    ROUTER_MODEL   model for the routing call (default: CHAT_MODEL)
"""

from __future__ import annotations

import asyncio
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from core.llm import call, call_json
from core.log import log_error

TOOLS_DIR = Path(os.getenv("TOOLS_DIR") or Path(__file__).resolve().parent.parent / "tools")
NAME_RE = re.compile(r"^[a-z0-9_-]{1,40}$")


@dataclass
class Tool:
    name: str
    description: str
    mode: str            # "auto" | "always"
    body: str
    model: Optional[str] = None
    temperature: float = 0.5
    max_tokens: int = 400
    path: str = ""


_cache: dict[str, tuple[float, Optional[Tool]]] = {}


def _parse(path: Path) -> Optional[Tool]:
    text = path.read_text(encoding="utf-8")
    meta: dict[str, str] = {}
    body = text
    m = re.match(r"^---\s*\n(.*?)\n---\s*\n?(.*)$", text, re.S)
    if m:
        body = m.group(2)
        for line in m.group(1).splitlines():
            if ":" in line and not line.lstrip().startswith("#"):
                k, v = line.split(":", 1)
                meta[k.strip().lower()] = re.sub(r"\s+#.*$", "", v).strip()
    body = body.strip()
    name = (meta.get("name") or path.stem).lower().replace(" ", "-")
    if not NAME_RE.match(name) or not body:
        return None
    mode = meta.get("mode", "auto").lower()
    try:
        temp = float(meta.get("temperature", 0.5))
        mx = int(meta.get("max_tokens", 400))
    except ValueError:
        temp, mx = 0.5, 400
    return Tool(name=name, description=meta.get("description", ""), mode="always" if mode == "always" else "auto",
                body=body, model=meta.get("model") or None, temperature=temp, max_tokens=mx, path=str(path))


def load_tools() -> dict[str, Tool]:
    """All valid tools, keyed by name. Cheap enough to call on every message."""
    tools: dict[str, Tool] = {}
    if not TOOLS_DIR.is_dir():
        return tools
    seen = set()
    for p in sorted(TOOLS_DIR.glob("*.md")):
        if p.name.startswith("_") or p.name.lower() == "readme.md":
            continue
        key = str(p)
        seen.add(key)
        try:
            mtime = p.stat().st_mtime
            if key not in _cache or _cache[key][0] != mtime:
                _cache[key] = (mtime, _parse(p))
            tool = _cache[key][1]
        except Exception as e:
            log_error("Tools", f"could not load {p.name}", exc=e)
            continue
        if tool:
            tools[tool.name] = tool
    for k in [k for k in _cache if k not in seen]:
        del _cache[k]
    return tools


async def run_tool(tool: Tool, text: str, history: Optional[list] = None):
    """Run one tool. Returns a core.llm.Result (text, tokens, model)."""
    recent = ""
    if history:
        lines = [f"{m['role']}: {m['content']}" for m in history[-4:] if m.get("content")]
        if lines:
            recent = "RECENT CONVERSATION:\n" + "\n".join(lines) + "\n\n"
    return await call(f"{recent}MESSAGE:\n{text}", system=tool.body, model=tool.model,
                      temperature=tool.temperature, max_tokens=tool.max_tokens, full=True)


async def pick_tools(message: str, candidates: list[Tool]) -> list[Tool]:
    """Router: ask a small model which (if any) of the 'auto' tools would help. Never raises."""
    if not candidates:
        return []
    listing = "\n".join(f"- {t.name}: {t.description or '(no description)'}" for t in candidates)
    try:
        data = await call_json(
            f"TOOLS:\n{listing}\n\nUSER MESSAGE:\n{message}",
            system=("You decide which helper tools, if any, would genuinely help in answering the user's message. "
                    'Reply with JSON only: {"use": ["tool_name"]}. Use [] when none are needed. Choose at most two.'),
            model=os.getenv("ROUTER_MODEL") or None, temperature=0, max_tokens=80)
        names = data.get("use", []) if isinstance(data, dict) else []
    except Exception as e:
        log_error("Tools", "router failed", exc=e)
        return []
    by_name = {t.name: t for t in candidates}
    return [by_name[n] for n in names if isinstance(n, str) and n in by_name][:2]


def parse_direct(message: str, tools: dict[str, Tool]) -> Optional[tuple[Tool, str]]:
    """'/checkin I'm fine' -> (checkin tool, "I'm fine"). None when the message isn't a tool command."""
    m = re.match(r"^/([a-z0-9_-]{1,40})\s*(.*)$", message.strip(), re.S)
    if m and m.group(1) in tools and m.group(2).strip():
        return tools[m.group(1)], m.group(2).strip()
    return None
