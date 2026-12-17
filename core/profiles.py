"""
core/profiles.py
Per-headmate profile file (gizmo_profiles.json): the structure, plus reading helpers.

Writing happens in core/reflection.py. Reading for prompts happens via render_notes().
The file is live-editable: change it by hand while the server runs and the next
message sees it (see core/store.py).

Key spelling below is kept exactly as you wrote it (e.g. "What I Know" vs "What I know").
"""

import copy
import json
import os
from pathlib import Path

from core.store import JsonStore, _merge_defaults

MAX_RECENT = 15   # cap for the "recent ..." lists

# Reflection may never change these (restored from the stored copy after every merge).
# "recent conversations" is appended to by code, not rewritten by the model.
PROTECTED = [
    ("Gizmo_Rules", "Who I am"),
    ("Relationship Dynamic", "Surface Dynamic"),
    ("Relationship Dynamic", "Foundation"),
    ("recent conversations",),
]


def profile_key(name: str) -> str:
    return (name or "").strip().title()


def new_profile(name: str) -> dict:
    """The structure for one headmate."""
    return {
        "Gizmo_Rules": {
            "Who I am": "Gizmo",
            "Persona": "",
            "What I Know": "",
            "What to avoid": [],
            "Today Events": [],
        },
        "Relationship Dynamic": {
            "Surface Dynamic": "",
            "Foundation": f"Caring for {name}",
            "What I know": "",
            "Enjoys": [],
            "Dislikes": [],
            "misc": {
                "Kinks": [],
                "Rules": [],
                "Tasks": [],
                "Care": [],
                "Self-Care": [],
            },
        },
        "recent conversations": [],
        "recent tasks completed": [],
        "recent events": [],
    }


# Seed: Jess exists from the first run, with the dynamic you set.
_jess = new_profile("Jess")
_jess["Relationship Dynamic"]["Surface Dynamic"] = ""

PROFILES_PATH = Path(os.getenv("DATA_DIR", "./data")) / "gizmo_profiles.json"
profiles = JsonStore(PROFILES_PATH, {"Jess": _jess})


def get_profile(name: str) -> dict:
    """A copy of this headmate's profile, filled out to the current structure. Not saved."""
    key = profile_key(name)
    if not key:
        return {}
    stored = copy.deepcopy(profiles.get().get(key, {}))
    return _merge_defaults(stored, new_profile(key))


def _prune(v):
    """Drop empty strings/lists/dicts so the prompt only carries what's filled in."""
    if isinstance(v, dict):
        out = {k: p for k, x in v.items() if (p := _prune(x)) not in ("", [], {}, None)}
        return out
    if isinstance(v, list):
        return [p for x in v if (p := _prune(x)) not in ("", [], {}, None)]
    if isinstance(v, str):
        return v.strip()
    return v


def render_notes(name: str) -> str:
    """Profile as compact JSON text for the system prompt ('' if nothing to say)."""
    p = _prune(get_profile(name))
    return json.dumps(p, indent=1, ensure_ascii=False) if p else ""
